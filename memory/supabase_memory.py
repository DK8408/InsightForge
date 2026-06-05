
# ------------------------------------------------------------
# Capstone Project SimpliLearn Purdue University 
# Course Advanced Generative AI
# David Knecht May/June 2026 
# ------------------------------------------------------------



import os
from typing import Optional

import streamlit as st
from dotenv import load_dotenv
from supabase import create_client, Client


load_dotenv()


def get_supabase_client() -> Optional[Client]:
    """
    Create and return a Supabase client.

    The function first checks Streamlit secrets, then falls back to .env.
    This makes it work both locally and on Streamlit Cloud.
    """

    supabase_url = None
    supabase_key = None

    try:
        supabase_url = st.secrets.get("SUPABASE_URL")
        supabase_key = st.secrets.get("SUPABASE_KEY")
    except Exception:
        pass

    if not supabase_url:
        supabase_url = os.getenv("SUPABASE_URL")

    if not supabase_key:
        supabase_key = os.getenv("SUPABASE_KEY")

    if not supabase_url or not supabase_key:
        return None

    return create_client(supabase_url, supabase_key)


def get_memory_context(session_id: str, limit: int = 5) -> str:
    """
    Retrieve recent interactions for the current session and format
    them as a compact memory_context string.
    """

    supabase = get_supabase_client()

    if supabase is None:
        return ""

    try:
        response = (
            supabase
            .table("conversation_memory")
            .select("user_input, assistant_response, created_at")
            .eq("session_id", session_id)
            .order("created_at", desc=True)
            .limit(limit)
            .execute()
        )

        rows = response.data or []

        if not rows:
            return ""

        rows = list(reversed(rows))

        memory_lines = []

        for row in rows:
            user_input = row.get("user_input", "")
            assistant_response = row.get("assistant_response", "")

            memory_lines.append(f"User: {user_input}")
            memory_lines.append(f"Assistant: {assistant_response}")

        return "\n".join(memory_lines)

    except Exception as exc:
        return f"Memory retrieval failed: {exc}"


def save_interaction(
    session_id: str,
    user_input: str,
    assistant_response: str
) -> bool:
    """
    Save one user/assistant interaction into Supabase.
    """

    supabase = get_supabase_client()

    if supabase is None:
        return False

    try:
        supabase.table("conversation_memory").insert({
            "session_id": session_id,
            "user_input": user_input,
            "assistant_response": assistant_response
        }).execute()

        return True

    except Exception:
        return False


def clear_session_memory(session_id: str) -> bool:
    """
    Delete all stored interactions for one session.
    Useful for testing.
    """

    supabase = get_supabase_client()

    if supabase is None:
        return False

    try:
        supabase.table("conversation_memory").delete().eq(
            "session_id",
            session_id
        ).execute()

        return True

    except Exception:
        return False
