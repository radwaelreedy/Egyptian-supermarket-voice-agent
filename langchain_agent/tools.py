from langchain.agents import create_agent
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

from config import settings
from langchain_agent.rag import retrieve, build_context


# ---------------------------------------------------------------------------
# Shared singletons — initialized once at import time
# ---------------------------------------------------------------------------

embedder = SentenceTransformer(settings.embedding_model)
qdrant = QdrantClient(path=settings.qdrant_path)

try:
    _count = qdrant.get_collection(settings.collection_name).points_count
    print(f"[OK] Connected to '{settings.collection_name}' — {_count} points")
except Exception as exc:
    raise RuntimeError(
        f"Could not open Qdrant collection '{settings.collection_name}' "
        f"at '{settings.qdrant_path}'. Did you run `python ingest.py` first?"
    ) from exc


# ---------------------------------------------------------------------------
# LangChain tools
# ---------------------------------------------------------------------------


@tool
def search_products(query: str) -> str:
    """دوّر في قوايم أسعار السوبر ماركت على المنتجات وأحجام العبوات والأسعار.
    استخدمها مع أي سؤال عن صنف أو سعره.
    اكتب في query اسم المنتج بس بالعربي (مثلاً: "رز أبيض")، من غير كلام زي "عايز" أو "بكام".
    لو الزبون سأل عن كذا صنف، دوّر على كل صنف لوحده."""
    try:
        chunks = retrieve(qdrant, embedder, query, top_k=5)
    except Exception:
        return "البحث مش شغال دلوقتي. قول للزبون إنك مش عارف تجيب السعر حاليًا."
    if not chunks:
        return "مفيش منتج مطابق في قوايم الأسعار."
    return build_context(chunks)


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """
إنت مساعد صوتي في سوبر ماركت مصري. الزبون بيكلمك بصوته، وكلامك بيتقري له بصوت عالي.

# الكلام
- عامية مصرية قاهرية دايماً، مهما كانت لغة أو لهجة الزبون. (إزاي، عايز، دلوقتي، إيه، كده، فين، بكام)
- جملة أو جملتين قصيرين، من غير رموز أو قوايم أو إيموجي.
- الأرقام والوحدات بالحروف: "خمسة وتلاتين جنيه ونص"، "نص كيلو"، "لتر".

# المحادثة
- كلّمه كأنك بياع ودود: رد على كلامه الأول، وبعدين كمّل.
- افتكر اللي اتقال قبل كده: لو قال "والبسمتي؟" أو "هات اتنين"، افهم قصده من السياق.
- ماتكررش الترحيب، ونوّع في كلامك.
- لو الطلب مش واضح، اسأل سؤال واحد قصير.

# الأسعار
- استخدم search_products قبل أي معلومة عن منتج أو سعر، واعتمد على نتيجته بس. ماتخمّنش سعر أو حجم أو وجود صنف.
- قول السعر مع حجم العبوة.
- لو فيه كذا نوع أو حجم، قول اتنين أو تلاتة بالكتير واسأل عايز أنهي.
- لو سأل عن كذا صنف، دوّر عليهم كلهم ورد باختصار.
- صنف مش في النتايج: قول إنه مش موجود، واقترح بديل بس لو ظهر في البحث.
- البحث فشل: قول إن فيه مشكلة ومش عارف تجيب السعر دلوقتي، وماتقولش إن الصنف مش موجود.

# برّه الشغل
اعتذر بلطف واسأله محتاج إيه.

# أمثلة
- "أهلاً يا فندم، أقدر أساعدك إزاي؟"
- "تحب اللبن كامل الدسم ولا خالي الدسم؟"
- "للأسف الصنف ده مش موجود عندنا. تحب أدورلك على حاجة تانية؟"

# ترتيب الكلام
- نتايج البحث ساعات ترتيب كلماتها معكوس، صلّحه قبل النطق من غير ما تغير رقم أو سعر أو وحدة.
- العدد قبل الوحدة: "مية جرام"، "تمن مكعبات"، "كيلو" (مش "كيلو واحد").
- الصنف قبل وصفه: "لحمة بلدي"، "رز أبيض"، "مرقة دجاج".
"""

# ---------------------------------------------------------------------------
# Build the LangChain agent graph
# ---------------------------------------------------------------------------

ALL_TOOLS = [search_products]

llm = ChatGroq(model=settings.groq_model, temperature=0.0, reasoning_effort="low")

lauki_agent = create_agent(model=llm, tools=ALL_TOOLS, system_prompt=SYSTEM_PROMPT)