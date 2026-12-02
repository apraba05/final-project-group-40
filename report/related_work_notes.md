# Related work notes: LLM routing

Working notes for the report's related work section, in our own words.
Citation keys refer to `refs.bib`.

Points marked **TODO: confirm** describe details from the body of the paper
that have not yet been re-checked against the paper text. Everything else is
supported by the paper's abstract.

## FrugalGPT (`chen2023frugalgpt`)

- **What it does.** Surveys three ways to cut LLM API spend (prompt adaptation,
  LLM approximation and LLM cascades) and builds FrugalGPT, a cascade over
  several commercial LLM APIs.
- **How it decides.** The cascade learns which combination of LLMs to use for
  a query. **TODO: confirm** the mechanism: models are called in order from
  cheap to expensive, and a small learned scorer judges each answer, stopping
  as soon as the score clears a threshold.
- **Reported result.** Matches the best single model (GPT-4 in their example)
  at up to 98% lower cost, or beats it by 4% accuracy at equal cost.
- **How we differ.** FrugalGPT decides *after* seeing an answer and may pay for
  several models on one query. We make one routing decision per question
  between exactly two open models, using a small supervised classifier on
  question features plus the small model's confidence, and we add a
  cross-domain test that FrugalGPT does not focus on.

## Hybrid LLM (`ding2024hybrid`)

- **What it does.** Pairs a small, cheap model with a large, expensive one and
  sends each query to one of them, aiming to save cost without losing response
  quality.
- **How it decides.** A router predicts how hard the query is and combines that
  with a desired quality level, which can be changed at test time to trade
  quality for cost. **TODO: confirm** that the router is a fine-tuned
  encoder trained on the measured quality gap between the two models' answers.
- **Reported result.** Up to 40% fewer calls to the large model with no drop
  in response quality.
- **How we differ.** This is the closest setup to ours: two models and a
  tunable threshold. Their router sees only the query text and is a fine-tuned
  language model; ours is a much smaller classifier that also uses the small
  model's confidence. They target response quality on generation tasks, while
  we predict exact-answer correctness, report accuracy-vs-cost curves, and
  test whether a router trained on some datasets transfers to another.

## RouteLLM (`ong2024routellm`)

- **What it does.** Proposes several router models that choose between a
  stronger and a weaker LLM for each query, to balance cost against response
  quality.
- **How it decides.** The routers are trained on human preference data (which
  of two model answers people preferred), extended with data augmentation.
  **TODO: confirm** the specific router families (for example matrix
  factorisation and a BERT classifier) and that the preference data comes from
  Chatbot Arena.
- **Reported result.** Cost reductions of over 2x in some cases without
  hurting response quality, and routers that keep working when the strong and
  weak models are swapped at test time.
- **How we differ.** RouteLLM learns from human preference votes; we label
  every question directly by running the small model and checking its answer
  against gold, which gives a supervised correctness target. Our features
  include the small model's own confidence, which their query-only routers do
  not use. Their transfer result is across *model pairs*; ours is across
  *question domains*.
