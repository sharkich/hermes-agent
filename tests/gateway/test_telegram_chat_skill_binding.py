"""Telegram group-wide skill binding: ``channel_skill_bindings`` keyed by the group's chat id.

A forum topic's own ``group_topics`` skill replaces the group binding; the topic thread id is
never a binding key (topic ids repeat across groups); DMs and channels are not affected.
"""

import pytest

from gateway.config import Platform, PlatformConfig, load_gateway_config
from gateway.platforms.event import MessageType
# Keep this helper import BEFORE the adapter import: it installs the shared telegram mock and
# re-imports the adapter, so importing the adapter first would bind a stale class.
from tests.gateway.test_dm_topics import _ChatType, _make_mock_message
from plugins.platforms.telegram.adapter import TelegramAdapter

GROUP = -1005741888908
OTHER_GROUP = -1005929993384


def _adapter(bindings, group_topics=None):
    extra = {"channel_skill_bindings": bindings}
    if group_topics is not None:
        extra["group_topics"] = group_topics
    return TelegramAdapter(PlatformConfig(enabled=True, token="***", extra=extra))


def _forum_msg(chat_id=GROUP, thread_id=7):
    return _make_mock_message(
        chat_id=chat_id, chat_type=_ChatType.SUPERGROUP, thread_id=thread_id,
        is_topic_message=thread_id is not None, is_forum=True)


def _event(adapter, msg):
    return adapter._build_message_event(msg, MessageType.TEXT)


@pytest.mark.parametrize("bound_id", [str(GROUP), GROUP], ids=["str_id", "int_id"])
def test_new_forum_topic_gets_group_skills_str_or_int_id(bound_id):
    adapter = _adapter([{"id": bound_id, "skills": ["projects/poker-ai", "github/github-workflow"]}])
    assert _event(adapter, _forum_msg(thread_id=4242)).auto_skill == [
        "projects/poker-ai", "github/github-workflow"]


def test_general_topic_gets_group_skills():
    adapter = _adapter([{"id": str(GROUP), "skill": "projects/poker-ai"}])
    event = _event(adapter, _forum_msg(thread_id=None))
    assert event.source.thread_id == "1"  # forum General normalizes to "1"; not a binding key
    assert event.auto_skill == ["projects/poker-ai"]


def test_group_without_topics_gets_group_skills():
    adapter = _adapter([{"id": str(GROUP), "skills": ["projects/cml"]}])
    msg = _make_mock_message(chat_id=GROUP, chat_type=_ChatType.GROUP, is_forum=False)
    assert _event(adapter, msg).auto_skill == ["projects/cml"]


@pytest.mark.parametrize("topic_skill", ["devops", ["devops", "github/github-workflow"]], ids=["str", "list"])
def test_topic_skill_replaces_group_skills(topic_skill):
    adapter = _adapter(
        [{"id": str(GROUP), "skills": ["projects/poker-ai"]}],
        group_topics=[{"chat_id": GROUP, "topics": [{"name": "Ops", "thread_id": 7, "skill": topic_skill}]}])
    assert _event(adapter, _forum_msg(thread_id=7)).auto_skill == topic_skill


def test_empty_topic_skill_falls_through_to_group_skills():
    adapter = _adapter(
        [{"id": str(GROUP), "skills": ["projects/poker-ai"]}],
        group_topics=[{"chat_id": GROUP, "topics": [{"name": "Ops", "thread_id": 7, "skill": ""}]}])
    assert _event(adapter, _forum_msg(thread_id=7)).auto_skill == ["projects/poker-ai"]


def test_listed_topic_without_skill_falls_through_to_group_skills():
    adapter = _adapter(
        [{"id": str(GROUP), "skills": ["projects/poker-ai"]}],
        group_topics=[{"chat_id": GROUP, "topics": [{"name": "Ops", "thread_id": 7}]}])
    event = _event(adapter, _forum_msg(thread_id=7))
    assert event.source.chat_topic == "Ops"
    assert event.auto_skill == ["projects/poker-ai"]


def test_thread_id_is_never_a_binding_key():
    # A binding whose id equals a topic thread id must not match that topic in another group.
    adapter = _adapter([{"id": "7", "skills": ["wrong"]}, {"id": str(OTHER_GROUP), "skills": ["other"]}])
    assert _event(adapter, _forum_msg(thread_id=7)).auto_skill is None


def test_dm_and_channel_ignore_chat_bindings():
    adapter = _adapter([{"id": "111", "skills": ["dm-skill"]}, {"id": "-100999", "skills": ["chan-skill"]}])
    assert _event(adapter, _make_mock_message(chat_id=111)).auto_skill is None
    channel_msg = _make_mock_message(chat_id=-100999, chat_type=_ChatType.CHANNEL)
    assert _event(adapter, channel_msg).auto_skill is None


def test_unbound_group_has_no_skills():
    adapter = _adapter([{"id": str(OTHER_GROUP), "skills": ["other"]}])
    assert _event(adapter, _forum_msg()).auto_skill is None


@pytest.mark.parametrize("yaml_id", [f"'{GROUP}'", str(GROUP)], ids=["quoted_id", "int_id"])
def test_root_telegram_block_bindings_reach_adapter_extra(tmp_path, monkeypatch, yaml_id):
    """Live shape: a root-level ``telegram:`` block (not ``platforms.telegram``)."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123456:test-token-not-real")
    (tmp_path / "config.yaml").write_text(
        "telegram:\n"
        "  require_mention: true\n"
        "  channel_skill_bindings:\n"
        f"    - id: {yaml_id}\n"
        "      skills: [projects/poker-ai]\n",
        encoding="utf-8")
    extra = load_gateway_config().platforms[Platform.TELEGRAM].extra
    adapter = TelegramAdapter(PlatformConfig(enabled=True, token="***", extra=extra))
    assert _event(adapter, _forum_msg(thread_id=99)).auto_skill == ["projects/poker-ai"]
