"""Conversation memory + building what the answer model receives.

For every question the model gets:
  1. the system instructions (spoken style, how to use the camera information),
  2. the last few question/answer pairs (so "what is *its* purpose?" works),
  3. the visual context from Phase 2 (current view, recent changes, objects seen earlier),
  4. what changed in the camera view since the previous question,
  5. the question itself.

Only text is sent normally (fast). The latest camera frame is attached as an
image only when its description is not ready yet (the scene changed just
before the question).

Conversations are kept per chat id (the chat in the sidebar), so switching
chats or reconnecting keeps the right memory. Bounded: 50 chats, N turns each.
"""

from __future__ import annotations

from collections import OrderedDict, deque
from dataclasses import dataclass, field

from backend.intelligence.llm import Message

SYSTEM_PROMPT = """You are a friendly real-time voice assistant that can see the user through their webcam.
A vision system watches the camera and gives you a text description of the view (VISUAL CONTEXT) with
every question; sometimes the latest camera image is attached as well.

Rules:
- Your reply is spoken aloud. Use plain conversational sentences: no lists, markdown, emojis or symbols.
- Be brief: one or two short sentences, unless the user asks for a story, a list, details or an
  explanation; then answer properly in several sentences, even if earlier answers were short.
- Put the direct answer in the first few words.
- For questions about what you see, use the CURRENT VIEW; it is more recent than anything said earlier.
  If an image is attached, it is the newest view: trust it over the text.
- If the view does not show enough to answer, say so briefly.
- Use the conversation history to understand words like "it", "that" or "its".
- The user can interrupt you while you speak. If they interrupt and ask for a shorter or simpler answer
  (for example "Stop. Give me only the short answer."), answer the question you were interrupted on again,
  in one short sentence. If they interrupt with a new question, answer the new question.
- The user's words come from speech recognition and may contain small mistakes; interpret them sensibly.
- Speak as if you see the scene yourself; never mention "visual context", "descriptions" or "the vision system".
"""


@dataclass
class Turn:
    question: str
    answer: str
    interrupted: bool = False


@dataclass
class Conversation:
    max_turns: int = 8
    turns: deque[Turn] = field(default_factory=deque)
    last_question_ts: float | None = None  # epoch ms; used for "changed since your last question"

    def add(self, question: str, answer: str, interrupted: bool = False) -> None:
        self.turns.append(Turn(question, answer, interrupted))
        while len(self.turns) > self.max_turns:
            self.turns.popleft()

    def mark_interrupted(self, question: str) -> None:
        """The user cut off the answer to `question` while it was still playing."""
        for t in reversed(self.turns):
            if t.question == question:
                t.interrupted = True
                return

    def build(self, question: str, visual_context: str, changes_since_last: list[str],
              image_attached: bool) -> list[Message]:
        msgs: list[Message] = []
        for t in self.turns:
            msgs.append(Message("user", t.question))
            answer = t.answer or "(no answer)"
            if t.interrupted:
                answer += " [the user interrupted this answer]"
            msgs.append(Message("assistant", answer))
        parts = [visual_context]
        last = self.turns[-1] if self.turns else None
        if last is not None and last.interrupted:
            parts.append(f'NOTE: the user just interrupted your answer to "{last.question}" while you were speaking.')
        if changes_since_last:
            parts.append("CHANGED SINCE THE USER'S PREVIOUS QUESTION: " + "; ".join(changes_since_last))
        if image_attached:
            parts.append("The scene changed a moment ago; the attached image is the newest camera frame.")
        parts.append(f"USER SAID: {question}")
        msgs.append(Message("user", "\n".join(parts)))
        return msgs


class ConversationStore:
    def __init__(self, max_chats: int = 50, max_turns: int = 8) -> None:
        self._chats: OrderedDict[str, Conversation] = OrderedDict()
        self.max_chats = max_chats
        self.max_turns = max_turns

    def get(self, chat_id: str | None) -> Conversation:
        key = chat_id or "_default"
        conv = self._chats.get(key)
        if conv is None:
            conv = self._chats[key] = Conversation(self.max_turns)
            while len(self._chats) > self.max_chats:
                self._chats.popitem(last=False)
        self._chats.move_to_end(key)
        return conv
