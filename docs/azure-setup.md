# Azure setup (Free tier search + a small chat model)

About 30–45 minutes. AI Search on the Free tier costs nothing. The chat model is
paid per token from the Azure free-account credit; a full evaluation-and-demo
session is a few cents.

> Region: use **Australia East** for both resources. It is the closest region to NZ
> that offers both Azure AI Search and Azure OpenAI models.

## 0. Cost guard (2 min)

Portal → **Cost Management → Budgets → Add**: monthly budget of NZ$10 with an
email alert at 50%. Cheap insurance against a forgotten resource.

## 1. Resource group

Portal → **Resource groups → Create** → name `rg-nz-electricity-rag`, region Australia East.

or with the Azure CLI:

```bash
az group create -n rg-nz-electricity-rag -l australiaeast
```

## 2. Azure AI Search (Free tier)

Portal → **Create a resource → Azure AI Search** (may be labelled "AI Search"):

- Resource group: `rg-nz-electricity-rag`
- Service name: globally unique, e.g. `nzrag-<yourname>` → endpoint `https://nzrag-<yourname>.search.windows.net`
- Location: Australia East
- **Pricing tier: Free** (50 MB, 3 indexes, one free service per subscription)

or:

```bash
az search service create -n nzrag-<yourname> -g rg-nz-electricity-rag --sku free -l australiaeast
az search admin-key show --service-name nzrag-<yourname> -g rg-nz-electricity-rag
```

Copy the **endpoint** and the **primary admin key** (Settings → Keys).

Free-tier caveats worth knowing in an interview: no SLA, no scale-up, no semantic
ranker quota to speak of, and an inactive free service can be reclaimed. That is
fine for a demo; production would use Basic or above with managed identity
instead of API keys.

## 3. Chat model (Azure OpenAI in Azure AI Foundry)

Portal → **Create a resource → Azure OpenAI** (or create a project at
[ai.azure.com](https://ai.azure.com)), resource group as above, region Australia East,
pricing tier Standard S0.

Then in the Foundry portal → **Deployments → Deploy model** and pick the cheapest
current "mini" chat model in the catalogue (for example a `gpt-4.1-mini`-class or
newer model). Deployment type *Global Standard* is the cheapest. Note:

- the **deployment name** you chose
- the resource **endpoint** (`https://<resource>.openai.azure.com`)
- a **key** (Resource → Keys and Endpoint)

## 4. Local configuration

```bash
cp .env.example .env
# fill in AZURE_SEARCH_ENDPOINT, AZURE_SEARCH_API_KEY,
#         AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_KEY, AZURE_OPENAI_DEPLOYMENT
```

Build the Azure index from the committed snapshot and ask a question:

```bash
EMRAG_STORE=azure emrag ingest          # creates the index, uploads all chunks
EMRAG_STORE=azure emrag ingest          # run again: new=0 changed=0 ... (idempotent)
EMRAG_STORE=azure EMRAG_LLM=azure_openai emrag ask "Who runs the electricity registry?"
EMRAG_STORE=azure emrag eval --no-ablation --out eval/results-azure.md
```

Check it in the portal: Search service → **Indexes → nz-electricity → Search explorer**.
Try the filter `access/any(g: g eq 'staff')` to see the staff-only chunks.

## 5. GitHub Actions secrets

Repo → **Settings → Secrets and variables → Actions → New repository secret**:

| Secret | Value |
|---|---|
| `AZURE_SEARCH_ENDPOINT` | `https://nzrag-<yourname>.search.windows.net` |
| `AZURE_SEARCH_API_KEY` | admin key |

With these set, the `azure-eval` CI job and the weekly **Sync sources** workflow
keep the Azure index in sync and evaluate it. CI never needs the LLM key: retrieval
quality is what is gated, and that needs no model calls.

## Tear-down

```bash
az group delete -n rg-nz-electricity-rag
```
