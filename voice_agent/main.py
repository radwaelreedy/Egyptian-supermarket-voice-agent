import os
import sys

# Must run before the other imports.
os.environ["DISABLE_SAFETENSORS_CONVERSION"] = "1"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dotenv import load_dotenv

from livekit import agents
from langchain_core.messages import ToolMessage
from livekit.agents import Agent, AgentServer, AgentSession, TurnHandlingOptions, inference
from livekit.plugins import langchain as lk_langchain

from config import settings
from langchain_agent import lauki_agent
from livekit.plugins import elevenlabs

_ = load_dotenv()


def _is_tool_token(item: object) -> bool:
    """True for the (ToolMessage, metadata) pairs astream emits from the tools node."""
    return isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], ToolMessage)


class SpeechOnlyGraph:
    """Wraps the graph so tool return values never reach TTS."""

    def __init__(self, graph: object) -> None:
        self._graph = graph

    def astream(self, *args: object, **kwargs: object):
        inner = self._graph.astream(*args, **kwargs)

        async def _filtered():
            async for item in inner:
                if not _is_tool_token(item):
                    yield item

        return _filtered()


class LaukiAgent(Agent):
    """Egyptian supermarket voice agent backed by a LangChain agent graph."""

    def __init__(self) -> None:
        super().__init__(
            instructions=(
                "إنت مساعد صوتي في سوبر ماركت مصري. رد دايمًا بالعامية المصرية، "
                "بجمل قصيرة زي الكلام العادي. هات الأسعار من أداة البحث بس، "
                "ولو الصنف مش موجود قول إنه مش موجود."
            ),
            llm=lk_langchain.LLMAdapter(graph=SpeechOnlyGraph(lauki_agent)),
        )


server = AgentServer()


@server.rtc_session()
async def entrypoint(ctx: agents.JobContext):
    session = AgentSession(
        stt=inference.STT(model=settings.stt_model, language=settings.stt_language),
                tts=elevenlabs.TTS(
            voice_id=settings.tts_voice,
            model=settings.tts_model,
            language="ar",
        ),
    )

    await session.start(agent=LaukiAgent(), room=ctx.room)

    await session.generate_reply(
        user_input="رحّب بالعميل بالمصري كمساعد السوبر ماركت، واسأله محتاج يعرف سعر إيه."
    )


if __name__ == "__main__":
    agents.cli.run_app(server)