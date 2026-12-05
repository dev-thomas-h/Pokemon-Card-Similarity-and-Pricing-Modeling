#!/usr/bin/env python3
"""
scripts/fetch_tcgdex_market.py
Stage 0 of the Pokémon Card Similarity & Price Maturation pipeline.

Fetches fresh Pokémon TCG physical sets (dynamically excluding Pokémon TCG Pocket),
enriched set metadata, card catalog updates, and live TCGplayer/Cardmarket pricing
directly from the TCGdex REST API (https://api.tcgdex.net/v2/en/).

Key guarantees:
- Resumable via per-day JSONL checkpointing (data/pricing/.checkpoint-{YYYY-MM-DD}.jsonl).
- Exclusive process lock via fcntl on data/pricing/.refresh.lock.
- Completeness guard (--min-completion, default 0.98): never promotes a partial scrape
  to latest.json or overwrites catalog files if TCGdex suffers an outage.
- Compact archival output: writes data/pricing/{YYYY-MM-DD}.json.gz (~1.5 MB) and
  compact data/pricing/latest.json (~7 MB), plus smart-merges data/cards.json only when
  new sets/cards appear or non-pricing catalog metadata changes.
"""

import argparse
import asyncio
from collections import Counter
from datetime import datetime, timezone
import fcntl
import gzip
import json
import os
import random
import sys
import time
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import quote

import httpx

TCGDEX_BASE_URL = "https://api.tcgdex.net/v2/en"
DEFAULT_USER_AGENT = "pkm-card-data-weekly-refresh/1.0 (+https://github.com)"
VOLATILE_CARD_KEYS = {"pricing", "updated"}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def atomic_write_json(path: str, payload: Any, compact: bool = False, gzipped: bool = False) -> None:
    """Writes JSON atomically using a temporary sibling file + os.replace."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp_path = f"{path}.tmp.{os.getpid()}"
    try:
        if gzipped:
            with gzip.open(tmp_path, "wt", encoding="utf-8", compresslevel=6) as f:
                if compact:
                    json.dump(payload, f, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
                else:
                    json.dump(payload, f, ensure_ascii=False, indent=2, sort_keys=True)
        else:
            with open(tmp_path, "w", encoding="utf-8") as f:
                if compact:
                    json.dump(payload, f, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
                else:
                    json.dump(payload, f, ensure_ascii=False, indent=2)
        os.replace(tmp_path, path)
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def load_json_if_exists(path: str, default: Any) -> Any:
    if not os.path.exists(path):
        return default
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def catalog_fingerprint(obj: Any) -> Any:
    """Recursively strips volatile pricing/updated keys (including inside variants_detailed)."""
    if isinstance(obj, dict):
        return {
            k: catalog_fingerprint(v)
            for k, v in obj.items()
            if k not in VOLATILE_CARD_KEYS
        }
    if isinstance(obj, list):
        return [catalog_fingerprint(item) for item in obj]
    return obj


def build_pricing_entry(card: Dict[str, Any], set_id: str, fetched_at: str) -> Dict[str, Any]:
    """Builds the canonical pricing snapshot record matching data/pricing/latest.json."""
    pricing_raw = card.get("pricing") or {}
    entry: Dict[str, Any] = {
        "name": card.get("name"),
        "set": set_id,
        "localId": card.get("localId"),
    }
    dex_ids = card.get("dexId")
    if dex_ids:
        entry["dexId"] = dex_ids
    entry["fetched_at"] = fetched_at
    entry["pricing"] = {
        "cardmarket": pricing_raw.get("cardmarket"),
        "tcgplayer": pricing_raw.get("tcgplayer"),
    }
    return entry


def compute_coverage_and_freshness(
    pricing_snapshot: Dict[str, Dict[str, Any]],
    snapshot_date: str,
) -> Tuple[Dict[str, int], Optional[str], float, bool, bool]:
    """Computes pricing marketplace coverage and upstream timestamp diagnostics."""
    coverage = {
        "full": 0,
        "cardmarket_only": 0,
        "tcgplayer_only": 0,
        "none": 0,
    }
    upstream_dates: Counter = Counter()

    for entry in pricing_snapshot.values():
        p = entry.get("pricing") or {}
        cm = p.get("cardmarket")
        tcp = p.get("tcgplayer")
        has_cm = isinstance(cm, dict)
        has_tcp = isinstance(tcp, dict)

        if has_cm and has_tcp:
            coverage["full"] += 1
        elif has_cm:
            coverage["cardmarket_only"] += 1
        elif has_tcp:
            coverage["tcgplayer_only"] += 1
        else:
            coverage["none"] += 1

        # Track upstream updated date (prefer TCGplayer, fall back to Cardmarket)
        upd = None
        if has_tcp and isinstance(tcp.get("updated"), str) and len(tcp["updated"]) >= 10:
            upd = tcp["updated"][:10]
        elif has_cm and isinstance(cm.get("updated"), str) and len(cm["updated"]) >= 10:
            upd = cm["updated"][:10]
        if upd:
            upstream_dates[upd] += 1

    total_dated = sum(upstream_dates.values())
    if total_dated > 0:
        upstream_date, top_count = upstream_dates.most_common(1)[0]
        upstream_share = round(top_count / total_dated, 4)
        stale_upstream = upstream_date < snapshot_date
        mixed_upstream = upstream_share < 0.95
    else:
        upstream_date = None
        upstream_share = 0.0
        stale_upstream = True
        mixed_upstream = False

    return coverage, upstream_date, upstream_share, stale_upstream, mixed_upstream


async def request_json_with_retry(
    client: httpx.AsyncClient,
    url: str,
    max_retries: int,
    timeout: float,
) -> Tuple[Optional[Dict[str, Any]], Optional[int], Optional[str]]:
    """
    Performs a GET request with exponential backoff + jitter on 429/5xx/network errors.
    Returns (json_payload, status_code, error_message).
    """
    last_status: Optional[int] = None
    last_err: Optional[str] = None

    for attempt in range(max_retries + 1):
        try:
            resp = await client.get(url, timeout=timeout)
            last_status = resp.status_code

            if resp.status_code == 200:
                return resp.json(), 200, None

            if resp.status_code == 404:
                return None, 404, "HTTP 404"

            # Retryable status codes
            if resp.status_code in (429, 500, 502, 503, 504):
                retry_after = resp.headers.get("Retry-After")
                if retry_after:
                    try:
                        delay = min(float(retry_after), 30.0)
                    except ValueError:
                        delay = min(1.0 * (2 ** attempt), 20.0)
                else:
                    delay = min(0.75 * (2 ** attempt), 20.0) + random.uniform(0.0, 0.5)
                last_err = f"HTTP {resp.status_code}"
                if attempt < max_retries:
                    await asyncio.sleep(delay)
                    continue
                return None, resp.status_code, last_err

            # Non-retryable client error
            return None, resp.status_code, f"HTTP {resp.status_code}"

        except (httpx.TimeoutException, httpx.TransportError, json.JSONDecodeError) as exc:
            last_err = f"{type(exc).__name__}: {exc}"
            if attempt < max_retries:
                delay = min(0.75 * (2 ** attempt), 20.0) + random.uniform(0.0, 0.5)
                await asyncio.sleep(delay)
                continue
            return None, last_status, last_err

    return None, last_status, last_err


async def fetch_tcgp_set_ids(client: httpx.AsyncClient, max_retries: int, timeout: float) -> Set[str]:
    """Fetches all Pokémon TCG Pocket set IDs from /v2/en/series/tcgp for exclusion."""
    payload, status, err = await request_json_with_retry(
        client, f"{TCGDEX_BASE_URL}/series/tcgp", max_retries=max_retries, timeout=timeout
    )
    if payload is None:
        raise RuntimeError(f"Failed to fetch TCG Pocket series list ({status}): {err}")
    return {s["id"] for s in payload.get("sets", []) if "id" in s}


async def fetch_physical_sets(
    client: httpx.AsyncClient,
    tcgp_ids: Set[str],
    filter_sets: Optional[Set[str]],
    max_retries: int,
    timeout: float,
) -> List[Dict[str, Any]]:
    """Fetches /v2/en/sets and excludes TCG Pocket sets (and applies optional --sets filter)."""
    payload, status, err = await request_json_with_retry(
        client, f"{TCGDEX_BASE_URL}/sets", max_retries=max_retries, timeout=timeout
    )
    if not isinstance(payload, list):
        raise RuntimeError(f"Failed to fetch sets list ({status}): {err}")

    physical_sets = [s for s in payload if s.get("id") not in tcgp_ids]
    if filter_sets is not None:
        physical_sets = [s for s in physical_sets if s.get("id") in filter_sets]
    return physical_sets


async def fetch_set_details(
    client: httpx.AsyncClient,
    sets: List[Dict[str, Any]],
    concurrency: int,
    max_retries: int,
    timeout: float,
) -> Tuple[Dict[str, Dict[str, Any]], List[Tuple[str, str]], List[str]]:
    """
    Concurrently fetches /v2/en/sets/{set_id} to gather set metadata and authoritative card IDs.
    Returns (sets_metadata_map, list_of_(set_id, card_id), failed_set_ids).
    """
    sem = asyncio.Semaphore(concurrency)
    sets_meta: Dict[str, Dict[str, Any]] = {}
    card_tasks: List[Tuple[str, str]] = []
    failed_sets: List[str] = []

    async def _one(s: Dict[str, Any]) -> Tuple[str, Optional[Dict[str, Any]]]:
        sid = s["id"]
        url = f"{TCGDEX_BASE_URL}/sets/{quote(sid, safe='')}"
        async with sem:
            data, _, err = await request_json_with_retry(client, url, max_retries=max_retries, timeout=timeout)
            if data is None:
                print(f"  [WARN] Failed to fetch set '{sid}': {err}", flush=True)
            return sid, data

    results = await asyncio.gather(*[_one(s) for s in sets])
    brief_by_id = {s["id"]: s for s in sets}

    for sid, data in results:
        brief = brief_by_id[sid]
        if data is None:
            failed_sets.append(sid)
            continue

        release_date = data.get("releaseDate")
        release_year = int(release_date[:4]) if (isinstance(release_date, str) and len(release_date) >= 4) else None
        serie_obj = data.get("serie") or {}
        card_count = data.get("cardCount") or brief.get("cardCount") or {}

        sets_meta[sid] = {
            "id": sid,
            "name": data.get("name", brief.get("name")),
            "releaseDate": release_date,
            "releaseYear": release_year,
            "serie": serie_obj.get("name") if isinstance(serie_obj, dict) else None,
            "officialCardCount": card_count.get("official"),
            "totalCardCount": card_count.get("total"),
        }

        seen_in_set: Set[str] = set()
        for c in data.get("cards") or []:
            cid = c.get("id")
            if cid and cid not in seen_in_set:
                seen_in_set.add(cid)
                card_tasks.append((sid, cid))

    return sets_meta, card_tasks, failed_sets


def load_checkpoint(checkpoint_path: str) -> Tuple[Dict[str, Tuple[str, Dict[str, Any], str]], Set[str]]:
    """Loads previously fetched cards and permanent 404s from a daily JSONL checkpoint."""
    fetched: Dict[str, Tuple[str, Dict[str, Any], str]] = {}
    perm_404: Set[str] = set()
    if not os.path.exists(checkpoint_path):
        return fetched, perm_404

    with open(checkpoint_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            rtype = rec.get("type")
            if rtype == "card" and "card_id" in rec and "card" in rec:
                fetched[rec["card_id"]] = (rec["set_id"], rec["card"], rec["fetched_at"])
            elif rtype == "404" and "card_id" in rec:
                perm_404.add(rec["card_id"])
    return fetched, perm_404


async def fetch_all_cards(
    client: httpx.AsyncClient,
    card_tasks: List[Tuple[str, str]],
    checkpoint_path: Optional[str],
    resume: bool,
    concurrency: int,
    max_retries: int,
    timeout: float,
) -> Tuple[Dict[str, Tuple[str, Dict[str, Any], str]], List[str], List[str], int]:
    """
    Concurrently fetches full card + pricing JSON for every card in card_tasks.
    Returns (fetched_map, permanent_404_list, failed_cards_list, newly_fetched_count).
    """
    fetched: Dict[str, Tuple[str, Dict[str, Any], str]] = {}
    perm_404_set: Set[str] = set()

    if resume and checkpoint_path and os.path.exists(checkpoint_path):
        fetched, perm_404_set = load_checkpoint(checkpoint_path)
        print(
            f"Resumed checkpoint {os.path.basename(checkpoint_path)}: "
            f"{len(fetched):,} cards fetched, {len(perm_404_set)} permanent 404s.",
            flush=True,
        )

    pending = [(sid, cid) for (sid, cid) in card_tasks if cid not in fetched and cid not in perm_404_set]
    total_expected = len(card_tasks)
    print(
        f"Fetching {len(pending):,} pending cards ({total_expected:,} total expected, concurrency={concurrency})...",
        flush=True,
    )

    sem = asyncio.Semaphore(concurrency)
    failed_cards: List[str] = []
    newly_fetched = 0
    processed_pending = 0
    t_start = time.monotonic()

    ckpt_file = None
    if checkpoint_path:
        os.makedirs(os.path.dirname(os.path.abspath(checkpoint_path)), exist_ok=True)
        mode = "a" if resume else "w"
        ckpt_file = open(checkpoint_path, mode, encoding="utf-8")

    write_lock = asyncio.Lock()

    async def _fetch_one(sid: str, cid: str) -> None:
        nonlocal newly_fetched, processed_pending
        encoded_cid = quote(cid, safe="")
        url = f"{TCGDEX_BASE_URL}/cards/{encoded_cid}"

        async with sem:
            data, status, err = await request_json_with_retry(
                client, url, max_retries=max_retries, timeout=timeout
            )

        ts = utc_now_iso()
        async with write_lock:
            processed_pending += 1
            if data is not None:
                fetched[cid] = (sid, data, ts)
                newly_fetched += 1
                if ckpt_file is not None:
                    ckpt_file.write(
                        json.dumps(
                            {"type": "card", "set_id": sid, "card_id": cid, "fetched_at": ts, "card": data},
                            ensure_ascii=False,
                            separators=(",", ":"),
                        )
                        + "\n"
                    )
            elif status == 404:
                perm_404_set.add(encoded_cid)
                if ckpt_file is not None:
                    ckpt_file.write(
                        json.dumps({"type": "404", "set_id": sid, "card_id": cid}, ensure_ascii=False) + "\n"
                    )
            else:
                failed_cards.append(cid)

            if processed_pending % 1000 == 0 or processed_pending == len(pending):
                if ckpt_file is not None:
                    ckpt_file.flush()
                elapsed = max(time.monotonic() - t_start, 0.001)
                rate = processed_pending / elapsed
                print(
                    f"  Progress: {len(fetched):,}/{total_expected:,} fetched "
                    f"({processed_pending:,}/{len(pending):,} this run, "
                    f"{rate:.1f} req/s, 404s={len(perm_404_set)}, failed={len(failed_cards)})",
                    flush=True,
                )

    try:
        # Process in bounded batches to avoid allocating 22k coroutines with huge overhead simultaneously
        batch_size = 500
        for i in range(0, len(pending), batch_size):
            batch = pending[i : i + batch_size]
            await asyncio.gather(*[_fetch_one(sid, cid) for (sid, cid) in batch])
    finally:
        if ckpt_file is not None:
            ckpt_file.flush()
            ckpt_file.close()

    return fetched, sorted(perm_404_set), sorted(failed_cards), newly_fetched


def update_status_file(
    status_path: str,
    snapshot_date: str,
    run_record: Dict[str, Any],
    day_status: str,
    cards_count: int,
    expected_count: int,
    permanent_404: List[str],
    failed_cards: List[str],
    failed_sets: List[str],
    coverage: Dict[str, int],
    upstream_date: Optional[str],
    upstream_share: float,
    stale_upstream: bool,
    mixed_upstream: bool,
) -> Dict[str, Any]:
    """Updates data/pricing/status.json matching the existing historical schema."""
    status_doc = load_json_if_exists(status_path, {"days": {}, "latest_date": None, "latest_age_days": 0})
    days = status_doc.setdefault("days", {})
    day_entry = days.get(snapshot_date, {"runs": []})
    runs = day_entry.get("runs", [])
    runs.append(run_record)

    days[snapshot_date] = {
        "runs": runs,
        "status": day_status,
        "cards": cards_count,
        "expected": expected_count,
        "permanent_404": permanent_404,
        "failed_cards": failed_cards,
        "failed_sets": failed_sets,
        "coverage": coverage,
        "upstream_date": upstream_date,
        "upstream_share": upstream_share,
        "stale_upstream": stale_upstream,
        "mixed_upstream": mixed_upstream,
    }

    if day_status == "complete":
        complete_dates = [d for d, info in days.items() if info.get("status") == "complete"]
        if complete_dates:
            status_doc["latest_date"] = max(complete_dates)
            status_doc["latest_age_days"] = 0

    atomic_write_json(status_path, status_doc, compact=False)
    return status_doc


def merge_catalog(
    cards_path: str,
    fetched_map: Dict[str, Tuple[str, Dict[str, Any], str]],
    card_tasks: List[Tuple[str, str]],
) -> Tuple[Dict[str, Dict[str, Any]], List[str], int, int]:
    """
    Smart-merges fetched cards into existing data/cards.json.
    Only modifies an existing card entry when non-pricing catalog metadata actually changed,
    preventing unnecessary multi-megabyte git diffs when only prices updated.
    """
    existing_catalog: Dict[str, Dict[str, Any]] = load_json_if_exists(cards_path, {})
    existing_set_ids = set(existing_catalog.keys())
    new_sets: List[str] = []
    new_cards_count = 0
    updated_cards_count = 0

    for sid, cid in card_tasks:
        if cid not in fetched_map:
            continue
        _, card_obj, _ = fetched_map[cid]

        if sid not in existing_catalog:
            existing_catalog[sid] = {}
            if sid not in existing_set_ids:
                existing_set_ids.add(sid)
                new_sets.append(sid)

        set_bucket = existing_catalog[sid]
        if cid not in set_bucket:
            set_bucket[cid] = card_obj
            new_cards_count += 1
        else:
            if catalog_fingerprint(set_bucket[cid]) != catalog_fingerprint(card_obj):
                set_bucket[cid] = card_obj
                updated_cards_count += 1

    return existing_catalog, new_sets, new_cards_count, updated_cards_count


async def run_fetch(args: argparse.Namespace) -> int:
    started_at = utc_now_iso()
    t0 = time.monotonic()

    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.abspath(args.data_dir) if args.data_dir else os.path.join(base_dir, "data")
    pricing_dir = os.path.join(data_dir, "pricing")
    os.makedirs(pricing_dir, exist_ok=True)

    snapshot_date = args.date or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    is_subset = bool(args.sets)
    filter_sets = {s.strip() for s in args.sets.split(",") if s.strip()} if args.sets else None

    sets_path = os.path.join(data_dir, "sets.json")
    sets_meta_path = os.path.join(data_dir, "sets_metadata.json")
    cards_path = os.path.join(data_dir, "cards.json")
    status_path = os.path.join(pricing_dir, "status.json")
    latest_path = os.path.join(pricing_dir, "latest.json")
    dated_gz_path = os.path.join(pricing_dir, f"{snapshot_date}.json.gz")
    checkpoint_path = None if args.dry_run else os.path.join(pricing_dir, f".checkpoint-{snapshot_date}.jsonl")

    lock_path = os.path.join(pricing_dir, ".refresh.lock")
    lock_fd = open(lock_path, "w", encoding="utf-8")
    try:
        fcntl.flock(lock_fd.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print(f"ERROR: Another refresh process holds {lock_path}. Exiting.", file=sys.stderr)
        lock_fd.close()
        return 2

    lock_fd.write(f"{os.getpid()}\n")
    lock_fd.flush()

    try:
        limits = httpx.Limits(
            max_connections=max(args.concurrency * 2, 32),
            max_keepalive_connections=args.concurrency,
        )
        headers = {"User-Agent": DEFAULT_USER_AGENT}

        async with httpx.AsyncClient(headers=headers, limits=limits, follow_redirects=True) as client:
            print(f"[{snapshot_date}] Step 1/3: Fetching TCG Pocket exclusion list & physical sets...", flush=True)
            tcgp_ids = await fetch_tcgp_set_ids(client, max_retries=args.max_retries, timeout=args.timeout)
            physical_sets = await fetch_physical_sets(
                client,
                tcgp_ids=tcgp_ids,
                filter_sets=filter_sets,
                max_retries=args.max_retries,
                timeout=args.timeout,
            )
            print(
                f"  Discovered {len(physical_sets)} physical sets "
                f"(excluded {len(tcgp_ids)} TCG Pocket sets).",
                flush=True,
            )
            if not physical_sets:
                print("ERROR: Zero sets matched query. Check --sets filter or TCGdex API.", file=sys.stderr)
                return 1

            print(f"[{snapshot_date}] Step 2/3: Fetching set metadata & card manifests...", flush=True)
            fetched_sets_meta, card_tasks, failed_sets = await fetch_set_details(
                client,
                sets=physical_sets,
                concurrency=args.concurrency,
                max_retries=args.max_retries,
                timeout=args.timeout,
            )
            print(
                f"  Resolved {len(card_tasks):,} expected cards across {len(fetched_sets_meta)} sets "
                f"(failed sets: {len(failed_sets)}).",
                flush=True,
            )

            print(f"[{snapshot_date}] Step 3/3: Fetching full card objects & live market pricing...", flush=True)
            fetched_map, perm_404, failed_cards, newly_fetched = await fetch_all_cards(
                client,
                card_tasks=card_tasks,
                checkpoint_path=checkpoint_path,
                resume=not args.no_resume,
                concurrency=args.concurrency,
                max_retries=args.max_retries,
                timeout=args.timeout,
            )

        # Build pricing snapshot
        pricing_snapshot: Dict[str, Dict[str, Any]] = {}
        for sid, cid in card_tasks:
            if cid in fetched_map:
                f_sid, card_obj, f_ts = fetched_map[cid]
                pricing_snapshot[cid] = build_pricing_entry(card_obj, f_sid, f_ts)

        expected_count = len(card_tasks)
        eligible_count = max(expected_count - len(perm_404), 1)
        completion_ratio = len(pricing_snapshot) / eligible_count
        is_complete = (len(failed_sets) == 0) and (completion_ratio >= args.min_completion)

        coverage, upstream_date, upstream_share, stale_upstream, mixed_upstream = (
            compute_coverage_and_freshness(pricing_snapshot, snapshot_date)
        )

        duration_s = int(round(time.monotonic() - t0))
        finished_at = utc_now_iso()
        day_status = "complete" if is_complete else "partial"
        exit_code = 0 if is_complete else 1

        run_record = {
            "started_at": started_at,
            "finished_at": finished_at,
            "duration_s": duration_s,
            "fetched": newly_fetched,
            "status": day_status,
            "exit_code": exit_code,
            "trigger": args.trigger,
        }

        print("\n=== Fetch Diagnostics ===", flush=True)
        print(f"  Snapshot date:    {snapshot_date}", flush=True)
        print(f"  Status:           {day_status} ({completion_ratio:.2%} of {eligible_count:,} eligible)", flush=True)
        print(f"  Fetched total:    {len(pricing_snapshot):,} (newly fetched this run: {newly_fetched:,})", flush=True)
        print(f"  Permanent 404s:   {len(perm_404)} | Failed cards: {len(failed_cards)} | Failed sets: {len(failed_sets)}", flush=True)
        print(f"  Pricing coverage: {coverage}", flush=True)
        print(f"  Upstream date:    {upstream_date} (share={upstream_share:.2%}, stale={stale_upstream})", flush=True)
        print(f"  Elapsed time:     {duration_s}s", flush=True)

        new_sets: List[str] = []
        new_cards_count = 0
        updated_cards_count = 0
        cards_json_rewritten = False

        if not args.dry_run:
            # Always record run history in status.json (even when partial)
            update_status_file(
                status_path=status_path,
                snapshot_date=snapshot_date,
                run_record=run_record,
                day_status=day_status,
                cards_count=len(pricing_snapshot),
                expected_count=expected_count,
                permanent_404=perm_404,
                failed_cards=failed_cards,
                failed_sets=failed_sets,
                coverage=coverage,
                upstream_date=upstream_date,
                upstream_share=upstream_share,
                stale_upstream=stale_upstream,
                mixed_upstream=mixed_upstream,
            )

            if not is_complete:
                print(
                    f"\nERROR: Completeness guard triggered ({completion_ratio:.2%} < {args.min_completion:.2%}, "
                    f"failed_sets={len(failed_sets)}). Preserving existing latest.json & catalog files. "
                    f"Re-run to resume from checkpoint.",
                    file=sys.stderr,
                )
            else:
                # 1. Write gzipped dated snapshot & compact latest.json
                print(f"\nWriting {dated_gz_path} (gzipped)...", flush=True)
                atomic_write_json(dated_gz_path, pricing_snapshot, compact=True, gzipped=True)

                print(f"Writing {latest_path} (compact JSON)...", flush=True)
                atomic_write_json(latest_path, pricing_snapshot, compact=True, gzipped=False)

                # 2. Update sets.json & sets_metadata.json
                if is_subset and os.path.exists(sets_path):
                    existing_sets = load_json_if_exists(sets_path, [])
                    by_id = {s["id"]: s for s in existing_sets}
                    for s in physical_sets:
                        by_id[s["id"]] = s
                    atomic_write_json(sets_path, list(by_id.values()), compact=False)
                else:
                    atomic_write_json(sets_path, physical_sets, compact=False)

                merged_meta = load_json_if_exists(sets_meta_path, {})
                merged_meta.update(fetched_sets_meta)
                atomic_write_json(sets_meta_path, merged_meta, compact=False)

                # 3. Smart-merge data/cards.json (only rewrite when catalog actually changed or file missing)
                merged_catalog, new_sets, new_cards_count, updated_cards_count = merge_catalog(
                    cards_path=cards_path,
                    fetched_map=fetched_map,
                    card_tasks=card_tasks,
                )
                if new_cards_count > 0 or updated_cards_count > 0 or not os.path.exists(cards_path):
                    print(
                        f"Updating {cards_path} (new_sets={len(new_sets)}, "
                        f"new_cards={new_cards_count}, updated_cards={updated_cards_count})...",
                        flush=True,
                    )
                    atomic_write_json(
                        cards_path,
                        merged_catalog,
                        compact=not args.pretty_cards,
                        gzipped=False,
                    )
                    cards_json_rewritten = True
                else:
                    print(f"No catalog metadata changes detected; leaving {cards_path} unchanged.", flush=True)

                # 4. Remove checkpoint file after clean completion
                if checkpoint_path and os.path.exists(checkpoint_path):
                    os.remove(checkpoint_path)

        summary = {
            "snapshot_date": snapshot_date,
            "status": day_status,
            "dry_run": args.dry_run,
            "is_subset": is_subset,
            "sets_fetched": len(fetched_sets_meta),
            "tcgp_sets_excluded": len(tcgp_ids),
            "expected_cards": expected_count,
            "fetched_cards": len(pricing_snapshot),
            "newly_fetched_cards": newly_fetched,
            "completion_ratio": round(completion_ratio, 4),
            "permanent_404": perm_404,
            "failed_cards_count": len(failed_cards),
            "failed_sets": failed_sets,
            "coverage": coverage,
            "upstream_date": upstream_date,
            "upstream_share": upstream_share,
            "stale_upstream": stale_upstream,
            "mixed_upstream": mixed_upstream,
            "new_sets": new_sets,
            "new_cards_count": new_cards_count,
            "updated_cards_count": updated_cards_count,
            "cards_json_rewritten": cards_json_rewritten,
            "duration_s": duration_s,
        }

        if args.summary_json:
            atomic_write_json(args.summary_json, summary, compact=False)

        return exit_code

    finally:
        try:
            fcntl.flock(lock_fd.fileno(), fcntl.LOCK_UN)
        finally:
            lock_fd.close()
            if os.path.exists(lock_path):
                try:
                    os.remove(lock_path)
                except OSError:
                    pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fetch fresh Pokémon TCG sets, card catalog updates, and live market pricing from TCGdex."
    )
    parser.add_argument("--data-dir", type=str, default=None, help="Target data directory (default: repo data/)")
    parser.add_argument("--date", type=str, default=None, help="Snapshot date YYYY-MM-DD (default: today UTC)")
    parser.add_argument("--sets", type=str, default=None, help="Optional comma-separated set IDs for targeted test runs")
    parser.add_argument("--concurrency", type=int, default=16, help="Max concurrent HTTP requests (default: 16)")
    parser.add_argument("--max-retries", type=int, default=4, help="Max retries for 429/5xx/timeouts (default: 4)")
    parser.add_argument("--timeout", type=float, default=20.0, help="Per-request timeout in seconds (default: 20.0)")
    parser.add_argument(
        "--min-completion",
        type=float,
        default=0.98,
        help="Minimum eligible card completion ratio to promote latest.json (default: 0.98)",
    )
    parser.add_argument("--no-resume", action="store_true", help="Ignore any existing daily checkpoint and start fresh")
    parser.add_argument("--dry-run", action="store_true", help="Fetch and validate without modifying files on disk")
    parser.add_argument(
        "--pretty-cards",
        action="store_true",
        help="Write data/cards.json with indent=2 instead of compact JSON",
    )
    parser.add_argument(
        "--trigger",
        type=str,
        default="manual",
        choices=["manual", "scheduled"],
        help="Run trigger label recorded in status.json (default: manual)",
    )
    parser.add_argument(
        "--summary-json",
        type=str,
        default=None,
        help="Optional path to write machine-readable fetch summary JSON",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    exit_code = asyncio.run(run_fetch(args))
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
