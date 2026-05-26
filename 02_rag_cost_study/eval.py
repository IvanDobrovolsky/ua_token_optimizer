"""
Quality evaluation: send RAG queries to 3 models, judge with Opus.
Models: Gemini 2.5 Flash, GPT-5.4 Mini, Llama 4 (via OpenRouter)
Judge: Claude Opus 4.6 (blind — no model names shown)
"""

import json
import os
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ua_token_optimizer.retriever import ServiceRouter

DATA_DIR = Path(__file__).parent / "data"
RESULTS_DIR = Path(__file__).parent / "results"

JUDGE_PROMPT = """You are evaluating a Ukrainian-language AI assistant response.
Score ONLY based on the provided context — do not use external knowledge.

Context provided to the assistant:
{context}

User question:
{question}

Assistant response:
{response}

Score on 3 dimensions (1-5 each):
1. ACCURACY: Does the response match the provided context? No hallucinations? No fabricated facts?
2. COMPLETENESS: Does it address all parts of the question?
3. FLUENCY: Natural Ukrainian language, correct grammar, no surzhyk (Russian-Ukrainian mix)?

Return ONLY valid JSON:
{{"accuracy": N, "completeness": N, "fluency": N, "reasoning": "one sentence"}}"""


def call_gemini(prompt: str) -> tuple[str, dict]:
    """Call Gemini 2.5 Flash."""
    from google import genai
    client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
    )
    usage = {"input": response.usage_metadata.prompt_token_count,
             "output": response.usage_metadata.candidates_token_count}
    return response.text, usage


def call_gpt(prompt: str) -> tuple[str, dict]:
    """Call GPT-5.4 Mini."""
    from openai import OpenAI
    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
    )
    usage = {"input": response.usage.prompt_tokens,
             "output": response.usage.completion_tokens}
    return response.choices[0].message.content, usage


def call_llama(prompt: str) -> tuple[str, dict]:
    """Call Llama 4 Scout via OpenRouter."""
    from openai import OpenAI
    client = OpenAI(
        api_key=os.environ["OPENROUTER_API_KEY"],
        base_url="https://openrouter.ai/api/v1",
    )
    response = client.chat.completions.create(
        model="meta-llama/llama-4-scout",
        messages=[{"role": "user", "content": prompt}],
    )
    usage = {"input": response.usage.prompt_tokens if response.usage else 0,
             "output": response.usage.completion_tokens if response.usage else 0}
    return response.choices[0].message.content, usage


def call_opus_judge(context: str, question: str, response: str) -> dict:
    """Judge a response with Claude Opus (blind)."""
    import anthropic
    client = anthropic.Anthropic()
    prompt = JUDGE_PROMPT.format(context=context, question=question, response=response)
    msg = client.messages.create(
        model="claude-opus-4-20250514",
        max_tokens=300,
        messages=[{"role": "user", "content": prompt}],
    )
    text = msg.content[0].text
    # Parse JSON from response
    try:
        # Find JSON in response
        start = text.index("{")
        end = text.rindex("}") + 1
        return json.loads(text[start:end])
    except (ValueError, json.JSONDecodeError):
        return {"accuracy": 0, "completeness": 0, "fluency": 0, "reasoning": f"Parse error: {text[:100]}"}


MODELS = {
    "gemini_flash": ("Gemini 2.5 Flash", call_gemini),
    "gpt_mini": ("GPT-5.4 Mini", call_gpt),
    "llama4": ("Llama 4 Scout", call_llama),
}


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # Load env
    os.environ.setdefault("GOOGLE_API_KEY", open("/etc/secrets/aistudio").read().strip())
    os.environ.setdefault("OPENAI_API_KEY", open("/etc/secrets/openai").read().strip())
    os.environ.setdefault("OPENROUTER_API_KEY", open("/etc/secrets/open-router").read().strip())
    os.environ.setdefault("ANTHROPIC_API_KEY", open("/etc/secrets/claude").read().strip())

    print("=" * 60)
    print("02 — Quality Evaluation")
    print("=" * 60)

    # Load queries + retriever
    router = ServiceRouter(DATA_DIR / "knowledge_base")
    queries = pd.read_parquet(DATA_DIR / "queries.parquet")
    print(f"Queries: {len(queries)} | Models: {len(MODELS)} | Judge: Opus")

    responses = []
    scores = []
    errors = []

    for qi, (_, q) in enumerate(queries.iterrows()):
        svc = q["category"]
        ctx = router.build_context(q["text_uk"], svc, top_k=3)
        full_prompt = f"{ctx}\n\nЗапитання: {q['text_uk']}\n\nВідповідай українською мовою."

        print(f"\n[{qi+1}/{len(queries)}] {q['id']} ({svc})")

        for model_key, (model_name, call_fn) in MODELS.items():
            try:
                start = time.time()
                response_text, usage = call_fn(full_prompt)
                latency = time.time() - start

                responses.append({
                    "query_id": q["id"],
                    "service": svc,
                    "model": model_key,
                    "model_name": model_name,
                    "response": response_text,
                    "input_tokens": usage["input"],
                    "output_tokens": usage["output"],
                    "latency_ms": int(latency * 1000),
                })
                print(f"  {model_name:<20} {usage['input']:>5}in {usage['output']:>5}out {latency:.1f}s")

            except Exception as e:
                errors.append(f"{q['id']}/{model_key}: {str(e)[:80]}")
                print(f"  {model_name:<20} ERROR: {str(e)[:60]}")

        # Brief pause between queries
        time.sleep(0.5)

    # Save responses
    df_resp = pd.DataFrame(responses)
    df_resp.to_parquet(RESULTS_DIR / "responses.parquet", index=False)
    print(f"\nSaved {len(df_resp)} responses")
    if errors:
        print(f"Errors: {len(errors)}")
        for e in errors[:5]:
            print(f"  {e}")

    # Judge with Opus
    print(f"\n{'='*60}")
    print("Judging with Opus (blind)...")
    print(f"{'='*60}")

    for ri, (_, r) in enumerate(df_resp.iterrows()):
        q = queries[queries["id"] == r["query_id"]].iloc[0]
        ctx = router.build_context(q["text_uk"], q["category"], top_k=3)

        try:
            score = call_opus_judge(ctx, q["text_uk"], r["response"])
            score["query_id"] = r["query_id"]
            score["model"] = r["model"]
            score["model_name"] = r["model_name"]
            score["avg"] = round((score["accuracy"] + score["completeness"] + score["fluency"]) / 3, 2)
            scores.append(score)
            print(f"  [{ri+1}/{len(df_resp)}] {r['model_name']:<20} A={score['accuracy']} C={score['completeness']} F={score['fluency']} avg={score['avg']}")
        except Exception as e:
            print(f"  [{ri+1}/{len(df_resp)}] {r['model_name']:<20} JUDGE ERROR: {str(e)[:60]}")

        time.sleep(0.3)

    df_scores = pd.DataFrame(scores)
    df_scores.to_parquet(RESULTS_DIR / "quality_scores.parquet", index=False)
    print(f"\nSaved {len(df_scores)} scores")

    # Summary
    print(f"\n{'='*60}")
    print("QUALITY SUMMARY")
    print(f"{'='*60}\n")

    for model_key in MODELS:
        model_scores = df_scores[df_scores["model"] == model_key]
        model_resp = df_resp[df_resp["model"] == model_key]
        if model_scores.empty:
            continue
        name = MODELS[model_key][0]
        avg_a = model_scores["accuracy"].mean()
        avg_c = model_scores["completeness"].mean()
        avg_f = model_scores["fluency"].mean()
        avg_all = model_scores["avg"].mean()
        avg_in = model_resp["input_tokens"].mean()
        avg_out = model_resp["output_tokens"].mean()
        avg_lat = model_resp["latency_ms"].mean()
        print(f"{name:<20} Acc={avg_a:.2f} Comp={avg_c:.2f} Flu={avg_f:.2f} | Avg={avg_all:.2f} | {avg_in:.0f}in {avg_out:.0f}out {avg_lat:.0f}ms")


if __name__ == "__main__":
    main()
