import sys
import asyncio

# Fix for Windows + Python 3.13: switch to SelectorEventLoop
# (ProactorEventLoop causes Streamlit to crash on Windows)
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

import os
import time
import streamlit as st
import pandas as pd

from engine import (
    fetch_gmail_metadata,
    get_clustered_data,
    generate_all_summaries,
    trash_cluster_emails,
    get_connected_email,
    logout,
)

st.set_page_config(
    page_title="Gmail Storage Cleaner",
    page_icon="📧",
    layout="wide",
)

st.markdown(
    """
    <style>
    .stProgress > div > div { border-radius: 8px; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("📧 Gmail Storage Cleaner")
st.caption("AI-powered email triage — fast, private, accurate")

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Configuration")
    num_emails = st.slider("Emails to scan", 50, 2000, 500, 50)
    num_clusters = st.slider("ML Clusters", 2, 12, 6)

    st.divider()
    st.subheader("🔑 Status")

    creds_ok = os.path.exists("credentials.json")
    gemini_ok = bool(os.environ.get("GEMINI_API_KEY", ""))
    token_exists = os.path.exists("token.json")

    if creds_ok:
        st.success("✅ credentials.json")
    else:
        st.error("❌ credentials.json missing")
        st.caption("Download from Google Cloud Console → APIs & Services → Credentials.")

    if gemini_ok:
        st.success("✅ GEMINI_API_KEY")
    else:
        st.warning("⚠️ GEMINI_API_KEY not set")

    # Connected account + switch button
    st.divider()
    st.subheader("📧 Connected Account")
    if token_exists:
        try:
            connected_email = get_connected_email()
            if connected_email:
                st.success(f"✅ {connected_email}")
                if st.button("🔄 Switch Account", use_container_width=True):
                    logout()
                    st.session_state["clustered_df"] = pd.DataFrame()
                    st.session_state["summaries"] = {}
                    st.session_state["last_sync"] = None
                    st.toast("Signed out. Run: python -c \"from engine import authenticate; authenticate()\" in terminal, then refresh.", icon="🔄")
                    st.rerun()
            else:
                st.warning("⚠️ Could not read account info")
        except RuntimeError as e:
            if "NOT_AUTHENTICATED" in str(e):
                st.error("❌ Token expired or invalid")
                st.info("Run this in your terminal:\n\n`python -c \"from engine import authenticate; authenticate()\"`\n\nThen refresh the page.")
            else:
                st.warning("⚠️ Could not read account info")
    else:
        st.warning("❌ Not signed in")
        st.info(
            "Run this in your terminal first:\n\n"
            "`python -c \"from engine import authenticate; authenticate()\"`\n\n"
            "Then refresh this page."
        )

    if os.path.exists("gmail_meta.db"):
        import sqlite3
        try:
            conn = sqlite3.connect("gmail_meta.db")
            cached = conn.execute("SELECT COUNT(*) FROM emails").fetchone()[0]
            conn.close()
            st.caption(f"💾 {cached:,} emails in local cache")
        except Exception:
            pass

    st.divider()
    st.caption("✅ Only cluster stats sent to Gemini — never your email content.")

# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
for key, default in [
    ("clustered_df", pd.DataFrame()),
    ("summaries", {}),
    ("last_sync", None),
]:
    if key not in st.session_state:
        st.session_state[key] = default

# ---------------------------------------------------------------------------
# Auth guard — show clear message if not authenticated
# ---------------------------------------------------------------------------
if not token_exists:
    st.warning("⚠️ You are not signed in to Gmail.")
    st.info(
        "**To get started:**\n\n"
        "1. Open a terminal in your project folder\n"
        "2. Run: `python -c \"from engine import authenticate; authenticate()\"`\n"
        "3. Sign in with Google in the browser that opens\n"
        "4. Come back here and refresh the page"
    )
    st.stop()

# ---------------------------------------------------------------------------
# Sync section
# ---------------------------------------------------------------------------
st.header("🔄 Sync & Analyze")

col_btn, col_info = st.columns([1, 3])
with col_btn:
    sync_clicked = st.button(
        "🔄 Sync Gmail", type="primary",
        disabled=not creds_ok, use_container_width=True,
    )
with col_info:
    if st.session_state.last_sync:
        st.caption(f"Last synced: {st.session_state.last_sync}")
    if not creds_ok:
        st.warning("Place `credentials.json` in this folder to begin.")

if sync_clicked:
    # Step 1 — Fetch
    st.markdown("**Step 1 of 3 — Fetching email metadata from Gmail…**")
    prog1 = st.progress(0)
    status1 = st.empty()

    def on_fetch(done, total):
        prog1.progress(done / max(total, 1))
        status1.caption(f"Fetched {done:,} / {total:,} emails")

    t0 = time.time()
    try:
        inserted = fetch_gmail_metadata(max_messages=num_emails, progress_cb=on_fetch)
        prog1.progress(1.0)
        elapsed = round(time.time() - t0, 1)
        status1.caption(f"✅ Done — {inserted:,} new emails added ({elapsed}s)")
    except RuntimeError as e:
        if "NOT_AUTHENTICATED" in str(e):
            st.error(
                "❌ Gmail token expired. Open your terminal and run:\n\n"
                "`python -c \"from engine import authenticate; authenticate()\"`\n\n"
                "Then refresh this page."
            )
        else:
            st.error(f"Gmail sync failed: {e}")
        st.stop()
    except Exception as e:
        st.error(f"Gmail sync failed: {e}")
        st.stop()

    # Step 2 — Cluster
    st.markdown("**Step 2 of 3 — Clustering emails by topic…**")
    prog2 = st.progress(0)
    try:
        df = get_clustered_data(num_clusters=num_clusters)
        st.session_state.clustered_df = df
        st.session_state.summaries = {}
        prog2.progress(1.0)
        st.caption(f"✅ {len(df):,} emails grouped into {df['cluster'].nunique()} clusters")
    except Exception as e:
        st.error(f"Clustering failed: {e}")
        st.stop()

    # Step 3 — Gemini (parallel)
    st.markdown("**Step 3 of 3 — Generating AI summaries (all clusters in parallel)…**")
    prog3 = st.progress(0)
    status3 = st.empty()
    with st.spinner("Asking Gemini to classify each cluster simultaneously…"):
        try:
            summaries = generate_all_summaries(st.session_state.clustered_df)
            st.session_state.summaries = summaries
            prog3.progress(1.0)
            status3.caption(f"✅ {len(summaries)} cluster summaries ready")
        except Exception as e:
            st.error(f"Gemini summarisation failed: {e}")

    st.session_state.last_sync = time.strftime("%Y-%m-%d %H:%M:%S")
    st.success("🎉 Analysis complete! Scroll down to see results.")

# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------
df: pd.DataFrame = st.session_state.clustered_df
summaries: dict = st.session_state.summaries


def _parse_summary(text: str):
    action_tag = "REVIEW"
    parsed = text
    if "Summary:" in text and "Action:" in text:
        try:
            parts = text.split("|")
            parsed = parts[0].replace("Summary:", "").strip()
            raw = parts[1].replace("Action:", "").strip().upper()
            for tag in ("PURGE", "REVIEW", "KEEP"):
                if tag in raw:
                    action_tag = tag
                    break
        except Exception:
            pass
    return parsed, action_tag


if not df.empty and summaries:
    st.divider()
    st.header("📊 Overview")

    total_mb = df["size_bytes"].sum() / (1024 * 1024)
    action_counts = {"PURGE": 0, "REVIEW": 0, "KEEP": 0}
    purge_ids: list[str] = []

    for cid, txt in summaries.items():
        _, tag = _parse_summary(txt)
        action_counts[tag] = action_counts.get(tag, 0) + 1
        if tag == "PURGE":
            purge_ids.extend(df[df["cluster"] == cid]["id"].tolist())

    purge_mb = df[df["id"].isin(purge_ids)]["size_bytes"].sum() / (1024 * 1024)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("📬 Emails Scanned", f"{len(df):,}")
    c2.metric("📦 Total Size", f"{total_mb:.1f} MB")
    c3.metric("🗑️ Reclaimable", f"{purge_mb:.1f} MB")
    c4.metric("🔴 PURGE clusters", action_counts["PURGE"])
    c5.metric("🟢 KEEP clusters", action_counts["KEEP"])

    # Purge All button
    if purge_ids:
        st.divider()
        if "purge_all_confirm" not in st.session_state:
            st.session_state.purge_all_confirm = False

        if not st.session_state.purge_all_confirm:
            if st.button(
                f"🗑️ Purge ALL {action_counts['PURGE']} PURGE clusters "
                f"({len(purge_ids):,} emails · {purge_mb:.1f} MB)",
                type="primary",
            ):
                st.session_state.purge_all_confirm = True
                st.rerun()
        else:
            st.warning(
                f"⚠️ This will move **{len(purge_ids):,} emails** ({purge_mb:.1f} MB) "
                "across ALL PURGE clusters to Gmail Trash."
            )
            ca, cb = st.columns(2)
            with ca:
                if st.button("✅ Yes, trash ALL", type="primary", key="yes_all"):
                    prog = st.progress(0)

                    def _all_progress(done, total):
                        prog.progress(done / max(total, 1))

                    with st.spinner("Batch-trashing all PURGE emails…"):
                        try:
                            ok, fail = trash_cluster_emails(purge_ids, progress_cb=_all_progress)
                            prog.progress(1.0)
                            if fail:
                                st.warning(f"Trashed {ok:,} emails. {len(fail)} failed.")
                            else:
                                st.success(f"✅ {ok:,} emails moved to Trash ({purge_mb:.1f} MB freed).")
                            st.session_state.clustered_df = get_clustered_data(num_clusters)
                            st.session_state.summaries = {}
                        except Exception as e:
                            st.error(f"Error: {e}")
                    st.session_state.purge_all_confirm = False
                    st.rerun()
            with cb:
                if st.button("❌ Cancel", key="cancel_all"):
                    st.session_state.purge_all_confirm = False
                    st.rerun()

    # Per-cluster cards
    st.divider()
    st.header("🗂️ Cluster Analysis")
    ICON = {"PURGE": "🔴", "REVIEW": "🟡", "KEEP": "🟢"}

    for cid in sorted(df["cluster"].unique()):
        cluster_slice = df[df["cluster"] == cid].copy()
        summary_text = summaries.get(cid, "Summary: No summary. | Action: REVIEW")
        parsed_summary, action_tag = _parse_summary(summary_text)

        cluster_mb = cluster_slice["size_bytes"].sum() / (1024 * 1024)
        top_senders = cluster_slice["sender"].value_counts().head(5).index.tolist()
        sample_subjects = cluster_slice["subject"].dropna().head(8).tolist()
        bulk_pct = round(
            (cluster_slice["bulk_ratio"].iloc[0] if "bulk_ratio" in cluster_slice.columns else 0) * 100
        )

        label = (
            f"{ICON.get(action_tag, '🟡')} Cluster {cid} — "
            f"{len(cluster_slice):,} emails · {cluster_mb:.2f} MB · **{action_tag}**"
        )

        with st.expander(label, expanded=(action_tag == "PURGE")):
            col_a, col_b = st.columns([2, 1])

            with col_a:
                st.markdown("**🤖 Gemini AI Insight**")
                if action_tag == "PURGE":
                    st.error(f"**PURGE** — {parsed_summary}")
                elif action_tag == "REVIEW":
                    st.warning(f"**REVIEW** — {parsed_summary}")
                else:
                    st.success(f"**KEEP** — {parsed_summary}")

                if bulk_pct > 0:
                    st.caption(f"🤖 {bulk_pct}% of senders match bulk/noreply patterns")

                st.markdown("**📝 Sample Subject Lines**")
                for subj in sample_subjects:
                    st.markdown(f"- {subj}")

                with st.expander(f"🔍 Preview all {len(cluster_slice):,} emails in this cluster"):
                    preview_df = cluster_slice[["sender", "subject", "date", "size_bytes"]].copy()
                    preview_df["size_bytes"] = (preview_df["size_bytes"] / 1024).round(1)
                    preview_df.columns = ["Sender", "Subject", "Date", "Size (KB)"]
                    st.dataframe(preview_df, use_container_width=True, height=300)

            with col_b:
                st.markdown("**📦 Footprint**")
                st.markdown(f"- Emails: **{len(cluster_slice):,}**")
                st.markdown(f"- Size: **{cluster_mb:.2f} MB**")
                st.markdown(f"- Unique senders: **{cluster_slice['sender'].nunique()}**")

                st.markdown("**👤 Top Senders**")
                for sender in top_senders:
                    display = sender if len(sender) <= 38 else sender[:35] + "…"
                    st.markdown(f"- {display}")

            if action_tag in ("PURGE", "REVIEW"):
                st.divider()
                confirm_key = f"confirm_{cid}"
                if confirm_key not in st.session_state:
                    st.session_state[confirm_key] = False

                if not st.session_state[confirm_key]:
                    btn_label = (
                        f"🗑️ Bulk Clear Cluster {cid}"
                        if action_tag == "PURGE"
                        else f"🗑️ Manually Delete Cluster {cid} (REVIEW)"
                    )
                    btn_type = "primary" if action_tag == "PURGE" else "secondary"
                    if st.button(btn_label, key=f"purge_{cid}", type=btn_type):
                        st.session_state[confirm_key] = True
                        st.rerun()
                else:
                    msg_ids = cluster_slice["id"].tolist()
                    st.warning(
                        f"⚠️ Move **{len(msg_ids):,} emails** ({cluster_mb:.2f} MB) "
                        f"from Cluster {cid} to Gmail Trash?"
                    )
                    cy, cn = st.columns(2)
                    with cy:
                        if st.button("✅ Yes, trash them", key=f"yes_{cid}", type="primary"):
                            prog = st.progress(0)

                            def _prog(done, total, _p=prog):
                                _p.progress(done / max(total, 1))

                            with st.spinner(f"Trashing {len(msg_ids):,} emails…"):
                                try:
                                    ok, fail = trash_cluster_emails(msg_ids, progress_cb=_prog)
                                    prog.progress(1.0)
                                    if fail:
                                        st.warning(f"Trashed {ok:,}. {len(fail)} failed.")
                                    else:
                                        st.success(f"✅ {ok:,} emails moved to Trash.")
                                except Exception as e:
                                    st.error(f"Error: {e}")
                            st.session_state[confirm_key] = False
                            st.rerun()
                    with cn:
                        if st.button("❌ Cancel", key=f"no_{cid}"):
                            st.session_state[confirm_key] = False
                            st.rerun()

elif df.empty and not summaries:
    st.info(
        "Click **🔄 Sync Gmail** to begin. "
        "Email metadata is fetched and analyzed locally — content never leaves your machine.",
        icon="👆",
    )
