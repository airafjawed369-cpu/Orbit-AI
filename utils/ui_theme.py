"""Futuristic dark-navy CSS theme and status badge helpers for ORBIT AI."""

from __future__ import annotations

from html import escape

import streamlit as st

from core.models import TaskStatus

STATUS_COLORS: dict[TaskStatus, str] = {
    TaskStatus.PENDING: "#64748B",
    TaskStatus.READY: "#38BDF8",
    TaskStatus.AWAITING_APPROVAL: "#F59E0B",
    TaskStatus.RUNNING: "#6366F1",
    TaskStatus.EVALUATING: "#A855F7",
    TaskStatus.RETRYING: "#FB923C",
    TaskStatus.COMPLETED: "#10B981",
    TaskStatus.FAILED: "#EF4444",
    TaskStatus.REJECTED: "#DC2626",
}


def inject_orbit_styles() -> None:
    """Inject custom dark-navy, electric-blue, and violet glassmorphic CSS."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Space+Grotesk:wght@600;700&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }
        h1, h2, h3, .orbit-brand {
            font-family: 'Space Grotesk', 'Inter', sans-serif !important;
            letter-spacing: -0.02em;
        }
        .stApp {
            background: radial-gradient(circle at 12% 10%, rgba(56, 189, 248, 0.08), transparent 36%),
                        radial-gradient(circle at 88% 12%, rgba(139, 92, 246, 0.10), transparent 38%),
                        #060914;
        }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #090E1F 0%, #060914 100%);
            border-right: 1px solid rgba(56, 189, 248, 0.16);
        }
        .orbit-card {
            background: linear-gradient(145deg, rgba(15, 23, 42, 0.88), rgba(11, 17, 32, 0.94));
            border: 1px solid rgba(56, 189, 248, 0.22);
            border-radius: 14px;
            padding: 1.1rem 1.25rem;
            margin-bottom: 0.9rem;
            box-shadow: 0 8px 28px rgba(2, 6, 23, 0.55);
            transition: border-color 0.25s ease, transform 0.2s ease, box-shadow 0.25s ease;
        }
        .orbit-card:hover {
            border-color: rgba(139, 92, 246, 0.55);
            box-shadow: 0 10px 32px rgba(56, 189, 248, 0.12);
        }
        .orbit-hero {
            background: linear-gradient(135deg, rgba(14, 24, 52, 0.92), rgba(24, 18, 56, 0.88));
            border: 1px solid rgba(139, 92, 246, 0.35);
            border-radius: 16px;
            padding: 1.35rem 1.5rem;
            margin-bottom: 1.1rem;
            box-shadow: 0 12px 36px rgba(15, 23, 42, 0.65);
        }
        .orbit-kpi-label {
            font-size: 0.74rem;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: #94A3B8;
            margin-bottom: 0.25rem;
        }
        .orbit-kpi-value {
            font-family: 'Space Grotesk', sans-serif;
            font-size: 1.45rem;
            font-weight: 700;
            color: #F8FAFC;
        }
        .orbit-badge {
            display: inline-flex;
            align-items: center;
            gap: 0.38rem;
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 600;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            color: #F8FAFC;
        }
        .orbit-pulse-dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            display: inline-block;
            animation: orbitPulse 1.8s ease-in-out infinite;
        }
        @keyframes orbitPulse {
            0%, 100% { opacity: 1; transform: scale(1); }
            50% { opacity: 0.45; transform: scale(1.28); }
        }
        .stButton > button {
            border-radius: 10px;
            border: 1px solid rgba(56, 189, 248, 0.28);
            transition: all 0.2s ease;
        }
        .stButton > button:hover {
            border-color: #38BDF8;
            box-shadow: 0 0 16px rgba(56, 189, 248, 0.22);
        }
        div[data-testid="stExpander"] {
            background: rgba(13, 19, 38, 0.72);
            border: 1px solid rgba(56, 189, 248, 0.18);
            border-radius: 12px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def status_badge_html(status: TaskStatus) -> str:
    """Render an HTML status pill with subtle pulse for active execution states."""
    color = STATUS_COLORS.get(status, "#64748B")
    is_live = status in (TaskStatus.RUNNING, TaskStatus.EVALUATING, TaskStatus.RETRYING)
    dot_html = (
        f"<span class='orbit-pulse-dot' style='background:#F8FAFC;'></span>"
        if is_live
        else ""
    )
    return (
        f"<span class='orbit-badge' style='background:{color}26;border:1px solid {color};color:{color};'>"
        f"{dot_html}{escape(status.value.replace('_', ' '))}"
        f"</span>"
    )


def render_kpi_card(label: str, value: str, accent: str = "#38BDF8") -> None:
    """Render a rounded dark-navy metric card with a colored top accent."""
    st.markdown(
        f"""
        <div class="orbit-card" style="border-top: 2px solid {accent};">
            <div class="orbit-kpi-label">{escape(label)}</div>
            <div class="orbit-kpi-value">{escape(value)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
