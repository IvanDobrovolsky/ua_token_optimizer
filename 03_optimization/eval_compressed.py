"""Quality eval: LLMLingua-compressed Ukrainian RAG prompts → 3 models → Opus judge."""
import os, sys, json, time
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent.parent))
os.environ.setdefault('GOOGLE_API_KEY', open('/etc/secrets/aistudio').read().strip())
os.environ.setdefault('OPENAI_API_KEY', open('/etc/secrets/openai').read().strip())
os.environ.setdefault('OPENROUTER_API_KEY', open('/etc/secrets/open-router').read().strip())
os.environ.setdefault('ANTHROPIC_API_KEY', open('/etc/secrets/claude').read().strip())

import pandas as pd
from pathlib import Path
from llmlingua import PromptCompressor
from ua_token_optimizer.retriever import ServiceRouter

RESULTS = Path(__file__).parent / 'results'
RESULTS.mkdir(exist_ok=True)

print("Loading LLMLingua-2...", flush=True)
compressor = PromptCompressor(model_name='microsoft/llmlingua-2-xlm-roberta-large-meetingbank', use_llmlingua2=True, device_map='cpu')
print("Loading retriever...", flush=True)
router = ServiceRouter('02_rag_cost_study/data/knowledge_base')
queries = pd.read_parquet('02_rag_cost_study/data/queries.parquet')
print(f"Ready: {len(queries)} queries\n", flush=True)

def call_gemini(p):
    from google import genai
    c = genai.Client(api_key=os.environ['GOOGLE_API_KEY'])
    r = c.models.generate_content(model='gemini-2.5-flash', contents=p)
    return r.text, {'input': r.usage_metadata.prompt_token_count, 'output': r.usage_metadata.candidates_token_count}

def call_gpt(p):
    from openai import OpenAI
    c = OpenAI()
    r = c.chat.completions.create(model='gpt-4o-mini', messages=[{'role':'user','content':p}])
    return r.choices[0].message.content, {'input': r.usage.prompt_tokens, 'output': r.usage.completion_tokens}

def call_llama(p):
    from openai import OpenAI
    c = OpenAI(api_key=os.environ['OPENROUTER_API_KEY'], base_url='https://openrouter.ai/api/v1')
    r = c.chat.completions.create(model='meta-llama/llama-4-scout', messages=[{'role':'user','content':p}])
    u = {'input': r.usage.prompt_tokens if r.usage else 0, 'output': r.usage.completion_tokens if r.usage else 0}
    return r.choices[0].message.content, u

# Llama 4 disabled — OpenRouter credits exhausted (402)
MODELS = {'gemini_flash': ('Gemini 2.5 Flash', call_gemini), 'gpt_mini': ('GPT-5.4 Mini', call_gpt)}

JUDGE = """You are evaluating a Ukrainian-language AI assistant response.
Score ONLY based on the provided context.

Context: {context}
Question: {question}
Response: {response}

Score 1-5 each:
1. ACCURACY: matches context, no hallucinations?
2. COMPLETENESS: addresses all parts?
3. FLUENCY: natural Ukrainian, correct grammar?

Return ONLY JSON: {{"accuracy": N, "completeness": N, "fluency": N, "reasoning": "..."}}"""

def judge(ctx, q, resp):
    import anthropic
    c = anthropic.Anthropic()
    m = c.messages.create(model='claude-opus-4-20250514', max_tokens=300, messages=[{'role':'user','content':JUDGE.format(context=ctx, question=q, response=resp)}])
    t = m.content[0].text
    try: return json.loads(t[t.index('{'):t.rindex('}')+1])
    except: return {'accuracy':0,'completeness':0,'fluency':0,'reasoning':'parse error'}

# === PHASE 1: Generate responses ===
print("="*60, flush=True)
print("PHASE 1: Generating responses (3 models × 45 queries)", flush=True)
print("="*60, flush=True)

responses = []
errors = []
for qi, (_, q) in enumerate(queries.iterrows()):
    ctx = router.build_context(q['text_uk'], q['category'], top_k=3)
    try:
        comp = compressor.compress_prompt(context=[ctx], question=q['text_uk'], rate=0.5)
        cctx = comp['compressed_prompt']
    except:
        cctx = ctx
    prompt = f"{cctx}\n\nЗапитання: {q['text_uk']}\n\nВідповідай українською мовою."

    for mk, (mn, fn) in MODELS.items():
        try:
            t0 = time.time()
            txt, u = fn(prompt)
            lat = time.time() - t0
            responses.append({'query_id':q['id'],'service':q['category'],'model':mk,'model_name':mn,'response':txt,'input_tokens':u['input'],'output_tokens':u['output'],'latency_ms':int(lat*1000)})
            if qi % 5 == 0:
                print(f"  [{qi+1}/45] {mn:<20} {u['input']:>5}in {u['output']:>5}out {lat:.1f}s", flush=True)
        except Exception as e:
            errors.append(f"{q['id']}/{mk}: {str(e)[:60]}")
            print(f"  [{qi+1}/45] {mn:<20} ERROR: {str(e)[:50]}", flush=True)
    time.sleep(0.3)

df_resp = pd.DataFrame(responses)
df_resp.to_parquet(RESULTS / 'llmlingua_responses.parquet', index=False)
print(f"\nPhase 1 done: {len(df_resp)} responses, {len(errors)} errors\n", flush=True)

# === PHASE 2: Judge with Opus ===
print("="*60, flush=True)
print("PHASE 2: Judging with Opus (blind)", flush=True)
print("="*60, flush=True)

scores = []
for ri, (_, r) in enumerate(df_resp.iterrows()):
    q = queries[queries['id']==r['query_id']].iloc[0]
    ctx = router.build_context(q['text_uk'], q['category'], top_k=3)
    try:
        comp = compressor.compress_prompt(context=[ctx], question=q['text_uk'], rate=0.5)
        cctx = comp['compressed_prompt']
    except:
        cctx = ctx
    try:
        s = judge(cctx, q['text_uk'], r['response'])
        s.update({'query_id':r['query_id'],'model':r['model'],'model_name':r['model_name']})
        s['avg'] = round((s['accuracy']+s['completeness']+s['fluency'])/3, 2)
        scores.append(s)
        if ri % 10 == 0:
            print(f"  [{ri+1}/{len(df_resp)}] {r['model_name']:<20} A={s['accuracy']} C={s['completeness']} F={s['fluency']}", flush=True)
    except Exception as e:
        print(f"  [{ri+1}/{len(df_resp)}] JUDGE ERROR: {str(e)[:50]}", flush=True)
    time.sleep(0.2)

df_scores = pd.DataFrame(scores)
df_scores.to_parquet(RESULTS / 'llmlingua_quality.parquet', index=False)

# === SUMMARY ===
print(f"\n{'='*60}", flush=True)
print("QUALITY: UNCOMPRESSED vs LLMLingua-COMPRESSED", flush=True)
print(f"{'='*60}\n", flush=True)

baseline = {'gemini_flash': 4.84, 'gpt_mini': 3.98, 'llama4': 3.95}
print(f"{'Model':<20} {'Baseline':>8} {'Compressed':>11} {'Delta':>7}", flush=True)
print('-'*50, flush=True)
for mk, (mn, _) in MODELS.items():
    ms = df_scores[df_scores['model']==mk]
    if ms.empty: continue
    ca = ms['avg'].mean()
    b = baseline.get(mk, 0)
    print(f"{mn:<20} {b:>8.2f} {ca:>11.2f} {ca-b:>+7.2f}", flush=True)

print("\nDone.", flush=True)
