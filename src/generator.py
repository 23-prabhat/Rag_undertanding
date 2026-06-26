from groq import Groq
from dotenv import load_dotenv

load_dotenv()


def get_client() -> Groq:
    return Groq()


def generate_answer(query: str, retrieved_chunks: list) -> str:
    context = "\n\n---\n\n".join([f"Source : {r['source']}\n{r['chunk'].page_content}"
                                  for r in retrieved_chunks])
    
    system_prompt = """You are a helpful assistant. Answer the user's question 
    using ONLY the context provided below. If the answer isn't in the context, 
    say "I don't have enough information to answer this."
    Always mention which source you used."""

    user_prompt = f"""Context:{context} Question: {query} Answer:"""

    response = get_client().chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user" , "content" : user_prompt}
        ],
        temperature=0.2
    )
    
    return response.choices[0].message.content
