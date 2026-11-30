"""Two integrity guards of the browser driver (no network; the page is scripted).

1. A prompt the page truncated (its composer has a length cap) must not be
   sent: the model would answer half a question and the caller could not tell
   that apart from a model that ignored the instructions. The driver refuses
   instead of asking half a question.
2. Every request says out loud which thread it went to, and why a new one was
   opened — the "same answer twice" symptom used to have no explanation in
   the log.
"""

from __future__ import annotations

import itertools
import json
import logging
import re

import pytest

from muse2api.accounts import Account
from muse2api.config import Settings
from muse2api.drivers.base import ChatRequest
from muse2api.drivers.browser.driver import BrowserDriver, _Tab
from muse2api.errors import UpstreamError

ACC = Account(id="a0", cookies={"hatch_sess": "x"})
LOGGER = "muse2api.drivers.browser.driver"
FILL_RE = re.compile(r"setter\.call\(ta, (\".*?\")\);", re.DOTALL)


def _page_len(text: str) -> int:
    """What the browser reports for ``text``: UTF-16 units, CRLF folded into LF."""
    folded = text.replace("\r\n", "\n").replace("\r", "\n")
    return len(folded.encode("utf-16-le")) // 2


class _ScriptedSession:
    """A fake page whose composer can hold fewer characters than it was given."""

    closed = False

    def __init__(self) -> None:
        self.href = "about:blank"  # a fresh tab
        self.path = "/thread/new"
        self.states: list[dict] = []
        self._last_state: dict = {"agentCount": 0, "lastText": "", "lastHtml": "",
                                  "generating": False, "approval": False,
                                  "attachments": [], "tail": ""}
        self.fills: list[str] = []
        self.clicks = 0
        self.max_chars: int | None = None
        """The composer's length cap; the page keeps only that many characters."""
        self.thread_no = 0
        """Every sent message lands in a thread of its own."""

    async def close(self) -> None:
        self.closed = True

    async def send(self, method: str, params: dict | None = None) -> dict:
        return {}

    def queue(self, *states: dict) -> None:
        self.states.extend(states)

    async def evaluate(self, script: str, timeout: float | None = None):
        if script == "location.href":
            return self.href
        if "router.push" in script:
            return True
        if "page.path ===" in script:  # FRESH_THREAD
            return True
        if "agentCount" in script:  # CHAT_STATE
            if self.states:
                self._last_state = self.states.pop(0)
            return self._last_state
        if "no-input" in script:  # fill_input
            match = FILL_RE.search(script)
            text = json.loads(match.group(1)) if match else ""
            self.fills.append(text)
            length = _page_len(text)
            if self.max_chars is not None:
                length = min(length, self.max_chars)
            self.thread_no += 1
            self.href = f"https://muse.ai/thread/t{self.thread_no}"
            return {"ok": True, "len": length}
        if "return 'missing'" in script:  # CLICK_SEND
            self.clicks += 1
            return "clicked"
        if script.startswith("!("):  # INPUT_EMPTY
            return True
        if "path: location.pathname" in script:  # PAGE_STATE
            return {"ready": True, "hasInput": True, "path": self.path, "head": ""}
        if "denied" in script:  # DENY_APPROVALS
            return []
        return None


def _reply(text: str, count: int = 1) -> dict:
    return {"agentCount": count, "lastText": text, "lastHtml": "", "generating": False,
            "approval": False, "attachments": [], "tail": ""}


@pytest.fixture
def rig(tmp_path, monkeypatch):
    ACC.meta.clear()  # no hot page left over from an earlier test
    session = _ScriptedSession()
    drv = BrowserDriver(Settings(_env_file=None, data_dir=tmp_path,
                                 account_max_concurrency=2, warm_threads=0))
    ids = itertools.count()

    async def fake_open(account: Account) -> _Tab:
        return _Tab(account.id, "ctx", f"t{next(ids)}", session)

    monkeypatch.setattr(drv, "_open_tab", fake_open)
    return drv, session


def _req(prompt: str, **kw) -> ChatRequest:
    return ChatRequest(prompt=prompt, model="muse-chat", timeout=10,
                       first_token_timeout=5, **kw)


# ------------------------------------------------------------ (a) truncation
async def test_a_truncated_prompt_is_never_sent(rig):
    drv, session = rig
    tab = await drv._checkout(ACC)
    session.max_chars = 64  # the page keeps only 64 characters
    with pytest.raises(UpstreamError, match="truncated"):
        await drv._send(tab, "x" * 200)
    assert session.clicks == 0  # nothing was sent to the model


async def test_the_truncation_is_reported_to_the_caller(rig):
    drv, session = rig
    tab = await drv._checkout(ACC)
    session.max_chars = 64
    with pytest.raises(UpstreamError) as exc:
        await drv._send(tab, "x" * 200)
    assert "64" in str(exc.value) and "200" in str(exc.value)


async def test_an_emoji_prompt_is_not_mistaken_for_a_truncated_one(rig):
    drv, session = rig
    tab = await drv._checkout(ACC)
    prompt = "paint a 🎨 with 🚀 rockets"
    await drv._send(tab, prompt)
    assert session.fills == [prompt]
    assert session.clicks == 1


async def test_crlf_prompts_are_not_mistaken_for_truncated_ones(rig):
    drv, session = rig
    tab = await drv._checkout(ACC)
    prompt = "first line\r\nsecond line\r\n"
    await drv._send(tab, prompt)
    assert session.fills == [prompt]
    assert session.clicks == 1


# ------------------------------------------------------------ (b) thread log
async def test_a_follow_up_says_it_continued_the_thread(rig, caplog):
    drv, session = rig
    first = _req("q1", conversation_hint="k1", turns=[("user", "q1")])
    session.queue({"agentCount": 0, "lastText": ""}, _reply("A1"))
    await drv.chat_complete(ACC, first)

    session.queue(_reply("A1"), _reply("A1"), _reply("A2", count=2))
    second = _req("q1 A1 q2", conversation_hint="k1",
                  turns=[("user", "q1"), ("assistant", "A1"), ("user", "q2")])
    with caplog.at_level(logging.INFO, logger=LOGGER):
        await drv.chat_complete(ACC, second)

    messages = [record.getMessage() for record in caplog.records]
    assert any(m.startswith("thread=follow-up (") and "hint='k1'" in m for m in messages)
    # Only the new user turn went to the thread, not the whole prompt.
    assert session.fills[-1] == "q2"


async def test_the_first_request_of_a_conversation_says_so(rig, caplog):
    drv, session = rig
    session.queue({"agentCount": 0, "lastText": ""}, _reply("A1"))
    first = _req("q1", conversation_hint="k1", turns=[("user", "q1")])
    with caplog.at_level(logging.INFO, logger=LOGGER):
        await drv.chat_complete(ACC, first)

    messages = [record.getMessage() for record in caplog.records]
    # Nothing was saved yet, so there is no conversation to continue.
    assert "thread=new (no saved conversation for this `user` yet, hint='k1')" in messages
    assert not any("does not continue this request" in m for m in messages)


async def test_a_new_thread_says_why_the_saved_one_does_not_fit(rig, caplog):
    drv, session = rig
    first = _req("q1", conversation_hint="k1", turns=[("user", "q1")])
    session.queue({"agentCount": 0, "lastText": ""}, _reply("A1"))
    await drv.chat_complete(ACC, first)

    # The client rewrote an earlier turn: the saved thread cannot continue it.
    session.queue({"agentCount": 0, "lastText": ""}, _reply("B1"))
    second = _req("q1 edited A1 q2", conversation_hint="k1",
                  turns=[("user", "q1 edited"), ("assistant", "A1"), ("user", "q2")])
    with caplog.at_level(logging.INFO, logger=LOGGER):
        await drv.chat_complete(ACC, second)

    messages = [record.getMessage() for record in caplog.records]
    assert any(m == "thread=new (the saved conversation does not continue this request, "
                    "hint='k1')" for m in messages)
    # The whole prompt was sent to the new thread.
    assert session.fills[-1] == "q1 edited A1 q2"


async def test_a_request_without_user_says_so_and_warns(rig, caplog):
    drv, session = rig
    session.queue({"agentCount": 0, "lastText": ""}, _reply("A1"))
    req = _req("q1 A1 q2", turns=[("user", "q1"), ("assistant", "A1"), ("user", "q2")])
    with caplog.at_level(logging.INFO, logger=LOGGER):
        await drv.chat_complete(ACC, req)

    messages = [record.getMessage() for record in caplog.records]
    assert "thread=new (no `user` in the request)" in messages
    assert any(m == "request continues a conversation but carries no `user`; "
                    "opening a new thread and sending the whole prompt" for m in messages)
    assert any(record.levelno == logging.WARNING for record in caplog.records)


async def test_a_single_question_without_user_does_not_warn(rig, caplog):
    drv, session = rig
    session.queue({"agentCount": 0, "lastText": ""}, _reply("A1"))
    req = _req("q1", turns=[("user", "q1")])
    with caplog.at_level(logging.INFO, logger=LOGGER):
        await drv.chat_complete(ACC, req)

    messages = [record.getMessage() for record in caplog.records]
    assert "thread=new (no `user` in the request)" in messages
    assert not any("carries no `user`" in m for m in messages)


async def test_a_system_prompt_alone_does_not_look_like_a_conversation(rig, caplog):
    drv, session = rig
    session.queue({"agentCount": 0, "lastText": ""}, _reply("A1"))
    req = _req("q1", turns=[("system", "be brief"), ("user", "q1")])
    with caplog.at_level(logging.INFO, logger=LOGGER):
        await drv.chat_complete(ACC, req)

    messages = [record.getMessage() for record in caplog.records]
    assert "thread=new (no `user` in the request)" in messages
    assert not any("carries no `user`" in m for m in messages)
