//! Optional second stage: the cross-encoder of experiments/reranker/rerank.py re-sorts the first
//! stage's candidates, reading the conversation and each passage together. With a pre-screen
//! (experiments/reranker/r12.py, exported with `--exit 3`) it runs as R12's cascade: the
//! pre-screen scores every candidate and the cross-encoder only its best `KEEP` plus the first
//! stage's first `FIRST`. The pre-screen's chat cannot see the passage in its first layers, so its
//! export reads the chat once (`chat.onnx`) and each passage against those states (`model.onnx`).
//! A request that gives the first stage's `hits` instead of `passages` is ranked as R11 ranks them
//! (`run` in experiments/reranker/r12_eval.py): the hits near the best, their same-article
//! neighbours and those of the last turns' picks, and a bonus for the articles the chat was on.
use super::{Result, fail, initialize_ort};
use hintweave::contextual::{Input, SEPARATOR};
use ort::{session::Session, value::Tensor};
use serde::{Deserialize, Serialize};
use std::{
    collections::{HashMap, HashSet},
    fs::File,
    io::{self, BufReader, Write},
    path::Path,
};
use tokenizers::Tokenizer;

/// Token budgets of `Pairs` in rerank.py: the conversation, then the whole pair.
const QUERY_LEN: usize = 128;
const MAX_LEN: usize = 320;
/// Pairs per ONNX call, sorted by length so a call pads little (rerank.py padded every pair to the
/// longest of the conversation).
const BATCH: usize = 16;
/// R12's cascade: the pre-screen's best 24 plus the first stage's first 8 (reports/reranker/r12-cascade.json).
const KEEP: usize = 24;
const FIRST: usize = 8;
/// R11's rules (reports/reranker/r12-cascade.json): hits within `MARGIN` cosine of the first; the
/// neighbours of the best `OWN` and of the last `BACK` turns' first `BACK`, `WIDTH` ids either side
/// in the same article; each stage's logit plus `COSINE * cosine + BONUS * bonus`.
const MARGIN: f32 = 0.20;
const OWN: usize = 10;
const BACK: usize = 3;
const WIDTH: i64 = 5;
const COSINE: f32 = 14.0;
const BONUS: f32 = 1.75;

#[derive(Deserialize)]
struct Request {
    #[serde(default)]
    history: Vec<String>,
    question: String,
    #[serde(default)]
    passages: Vec<String>,
    /// Added to both stages' logits, one per passage; R11 uses `14 * cosine + 1.75 * bonus`.
    #[serde(default)]
    prior: Vec<f32>,
    /// The first stage's hits, best first; given instead of `passages`.
    #[serde(default)]
    hits: Vec<Passage>,
    /// Every other passage within `WIDTH` ids of a hit or of a `previous` pick, for the neighbours.
    #[serde(default)]
    nearby: Vec<Passage>,
    /// The latest turns first: this tool's first passages for each (`id` and `title` suffice).
    #[serde(default)]
    previous: Vec<Vec<Passage>>,
}

#[derive(Deserialize)]
struct Passage {
    id: i64,
    title: String,
    #[serde(default)]
    text: String,
    #[serde(default)]
    cosine: f32,
}

#[derive(Serialize)]
#[serde(untagged)]
enum Reply {
    Passages(Response),
    Hits(Ranked),
}

#[derive(Serialize)]
struct Ranked {
    /// Passage ids, best first: the cross-encoder's picks, the rest of the pool, then the hits left out.
    ids: Vec<i64>,
    /// The final logit plus the prior, beside each id; null where the cross-encoder did not read it.
    scores: Vec<Option<f32>>,
}

#[derive(Serialize)]
struct Response {
    /// The cross-encoder's logit plus the prior; null for a passage the cascade did not send it.
    scores: Vec<Option<f32>>,
    order: Vec<usize>,
}

pub struct Reranker {
    tokenizer: Tokenizer,
    session: Session,
    /// A pre-screen's `chat.onnx`; `session` then takes `[CLS] passage [SEP]` blocks.
    chat: Option<Session>,
    cls: i64,
    sep: i64,
    pad: i64,
}

impl Reranker {
    /// Loads `model.onnx` (`logits` out), `chat.onnx` if the folder has one, and `tokenizer.json`
    /// from `folder`, such as an experiments/quantize/export_reranker_onnx.py export or its
    /// quantize.py int8 graph.
    pub fn load(folder: &Path, threads: usize) -> Result<Self> {
        let mut tokenizer = Tokenizer::from_file(folder.join("tokenizer.json"))?;
        // rerank.py cuts each side to its own budget, so the file's settings must not apply.
        tokenizer.with_truncation(None)?;
        tokenizer.with_padding(None);
        let id = |token: &str| {
            tokenizer
                .token_to_id(token)
                .map(i64::from)
                .ok_or_else(|| fail(format!("tokenizer has no {token}")))
        };
        let (cls, sep, pad) = (id("[CLS]")?, id("[SEP]")?, id("[PAD]")?);
        // Each call has its own [candidates, width] shape, and ONNX Runtime would keep a memory
        // pattern per shape.
        let open = |file: &str| -> Result<Session> {
            Ok(Session::builder()?
                .with_intra_threads(threads)
                .map_err(|e| fail(e.to_string()))?
                .with_memory_pattern(false)
                .map_err(|e| fail(e.to_string()))?
                .commit_from_file(folder.join(file))?)
        };
        let chat = folder
            .join("chat.onnx")
            .exists()
            .then(|| open("chat.onnx"))
            .transpose()?;
        Ok(Self {
            session: open("model.onnx")?,
            chat,
            tokenizer,
            cls,
            sep,
            pad,
        })
    }

    /// One relevance logit per passage for the conversation `history` (oldest first), then
    /// `question`.
    pub fn score<H: AsRef<str>, P: AsRef<str>>(
        &mut self,
        history: &[H],
        question: &str,
        passages: &[P],
    ) -> Result<Vec<f32>> {
        let (query, passages) = self.tokens(history, question, passages)?;
        let states = match self.chat.as_mut() {
            Some(chat) => Some(chat_states(chat, &[&query[..], &[self.sep]].concat())?),
            None => None,
        };
        let pairs = passages
            .iter()
            .map(|passage| match states {
                // model.onnx then has no token_type_ids input, so the types are never read.
                Some(_) => (
                    [&[self.cls][..], passage, &[self.sep]].concat(),
                    vec![1; passage.len() + 2],
                ),
                None => self.pair(&query, passage),
            })
            .collect::<Vec<_>>();
        let mut rows = (0..pairs.len()).collect::<Vec<_>>();
        rows.sort_by_key(|&i| pairs[i].0.len());
        let mut scores = vec![0.0; pairs.len()];
        for batch in rows.chunks(BATCH) {
            let part = batch.iter().map(|&i| &pairs[i]).collect::<Vec<_>>();
            for (&i, score) in batch.iter().zip(self.run_batch(&part, states.as_ref())?) {
                scores[i] = score;
            }
        }
        Ok(scores)
    }

    fn run_batch(
        &mut self,
        pairs: &[&(Vec<i64>, Vec<i64>)],
        states: Option<&(Vec<i64>, Vec<f32>)>,
    ) -> Result<Vec<f32>> {
        let width = pairs.iter().map(|(ids, _)| ids.len()).max().unwrap_or(0);
        let n = pairs.len();
        // rerank.py rounds the width up to a multiple of 64 for its GPU's buffer cache. The
        // attention mask hides padding either way, so pad only to the longest pair.
        let mut ids = vec![self.pad; n * width];
        let mut types = vec![0; n * width];
        let mut mask = vec![0; n * width];
        for (row, (pair, kinds)) in pairs.iter().enumerate() {
            let at = row * width;
            ids[at..at + pair.len()].copy_from_slice(pair);
            types[at..at + pair.len()].copy_from_slice(kinds);
            mask[at..at + pair.len()].fill(1);
        }
        let mut feed = Vec::new();
        for outlet in self.session.inputs() {
            if outlet.name() == "states" {
                let states =
                    states.ok_or_else(|| fail("model.onnx needs the chat.onnx beside it"))?;
                let tensor = Tensor::from_array((states.0.clone(), states.1.clone()))?;
                feed.push(("states".to_string(), tensor.upcast()));
                continue;
            }
            let values = match outlet.name() {
                "input_ids" => ids.clone(),
                "attention_mask" => mask.clone(),
                "token_type_ids" => types.clone(),
                other => return Err(fail(format!("unsupported input tensor {other}"))),
            };
            let tensor = Tensor::from_array(([n, width], values))?;
            feed.push((outlet.name().to_string(), tensor.upcast()));
        }
        let outputs = self.session.run(feed)?;
        let (shape, logits) = outputs
            .get("logits")
            .ok_or_else(|| fail("ONNX export has no logits"))?
            .try_extract_tensor::<f32>()?;
        if shape.len() != 2 || shape[0] != n as i64 || shape[1] != 1 {
            return Err(fail(format!("unexpected reranker output shape {shape:?}")));
        }
        Ok(logits.to_vec())
    }

    /// The conversation's token ids and each passage's, cut as `Pairs` in rerank.py cuts them.
    fn tokens<H: AsRef<str>, P: AsRef<str>>(
        &self,
        history: &[H],
        question: &str,
        passages: &[P],
    ) -> Result<(Vec<i64>, Vec<Vec<i64>>)> {
        let input = Input::new(history, question)?;
        // conversation(): newest turn first, so the cut to QUERY_LEN drops the oldest turns.
        let turns = input.text().rsplit(SEPARATOR).collect::<Vec<_>>();
        let query = self.ids(&turns.join(" | "), QUERY_LEN)?;
        let passages = passages
            .iter()
            .map(|text| {
                // passage(): TopiOCQA titles hold a literal [SEP], which must not read as the
                // boundary between conversation and passage.
                let text = text.as_ref().replace(SEPARATOR, " | ");
                self.ids(&text, MAX_LEN - query.len() - 3)
            })
            .collect::<Result<_>>()?;
        Ok((query, passages))
    }

    /// Token ids and token type ids of a `[CLS] conversation [SEP] passage [SEP]` pair.
    fn pair(&self, query: &[i64], passage: &[i64]) -> (Vec<i64>, Vec<i64>) {
        let ids = [&[self.cls][..], query, &[self.sep], passage, &[self.sep]].concat();
        let types = [vec![0; query.len() + 2], vec![1; passage.len() + 1]].concat();
        (ids, types)
    }

    /// The first `limit` token ids of `text`, without special tokens.
    fn ids(&self, text: &str, limit: usize) -> Result<Vec<i64>> {
        let encoding = self.tokenizer.encode(text, false)?;
        Ok(encoding.get_ids()[..encoding.len().min(limit)]
            .iter()
            .map(|&id| i64::from(id))
            .collect())
    }
}

/// The pre-screen chat's states for `ids` (conversation then [SEP]), read once per question.
fn chat_states(chat: &mut Session, ids: &[i64]) -> Result<(Vec<i64>, Vec<f32>)> {
    let input = Tensor::from_array(([1, ids.len()], ids.to_vec()))?;
    let outputs = chat.run(ort::inputs!["input_ids" => input])?;
    let (shape, values) = outputs
        .get("states")
        .ok_or_else(|| fail("chat.onnx has no states"))?
        .try_extract_tensor::<f32>()?;
    Ok((shape.to_vec(), values.to_vec()))
}

/// Passage indices by descending score. Ties keep the first stage's order, as the stable argsort
/// in rerank.py does.
pub fn order(scores: &[f32]) -> Vec<usize> {
    let mut order = (0..scores.len()).collect::<Vec<_>>();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
    order
}

/// R12's cascade picks: the `keep` best by the pre-screen, then any of the first `first` not
/// already in, as `dict.fromkeys([*top_keep, *range(first)])` in r12.py.
pub fn picks(pre: &[f32], keep: usize, first: usize) -> Vec<usize> {
    let mut picked = order(pre);
    picked.truncate(keep);
    for i in 0..first.min(pre.len()) {
        if !picked.contains(&i) {
            picked.push(i);
        }
    }
    picked
}

/// The cascade's ranking: the picked passages by their final score, then the rest by the
/// pre-screen's, as r12_eval.py ranks them.
pub fn cascade_order(pre: &[f32], picked: &[usize], fin: &[f32]) -> Vec<usize> {
    let mut out = order(fin)
        .into_iter()
        .map(|j| picked[j])
        .collect::<Vec<_>>();
    out.extend(order(pre).into_iter().filter(|i| !picked.contains(i)));
    out
}

/// The articles the bonus favours: each of the last `BACK` turns' first pick's, at most two.
fn hint(previous: &[Vec<Passage>]) -> Vec<&str> {
    let mut titles = Vec::new();
    for title in previous
        .iter()
        .take(BACK)
        .filter_map(|turn| turn.first())
        .map(|p| p.title.as_str())
    {
        if !titles.contains(&title) {
            titles.push(title);
        }
    }
    titles.truncate(2);
    titles
}

/// Same-article passages within `WIDTH` ids of each seed, in seed order, skipping `have` and repeats;
/// a passage missing from `known` is skipped.
fn neighbours(
    seeds: &[(i64, &str)],
    known: &HashMap<i64, &Passage>,
    have: &HashSet<i64>,
) -> Vec<i64> {
    let mut out = Vec::new();
    for &(k, title) in seeds {
        for n in k - WIDTH..=k + WIDTH {
            if n != k
                && !have.contains(&n)
                && !out.contains(&n)
                && known.get(&n).is_some_and(|p| p.title == title)
            {
                out.push(n);
            }
        }
    }
    out
}

/// R11's ranking of a request's hits; `first` is the pre-screen, or the cross-encoder itself.
fn rank(r: &Request, fin: &mut Reranker, pre: Option<&mut Reranker>) -> Result<Ranked> {
    let top = r.hits.first().ok_or_else(|| fail("hits is empty"))?.cosine;
    let hint = hint(&r.previous);
    let prior = |p: &Passage| {
        COSINE * p.cosine
            + if hint.contains(&p.title.as_str()) {
                BONUS
            } else {
                0.0
            }
    };
    let score = |model: &mut Reranker, ps: &[&Passage]| -> Result<Vec<f32>> {
        let text = ps.iter().map(|p| p.text.as_str()).collect::<Vec<_>>();
        let prior = ps.iter().map(|p| prior(p)).collect::<Vec<_>>();
        Ok(with_prior(
            model.score(&r.history, &r.question, &text)?,
            &prior,
        ))
    };
    let mut pool = r
        .hits
        .iter()
        .filter(|p| p.cosine >= top - MARGIN)
        .collect::<Vec<_>>();
    let screened = pre.is_some();
    let first = match pre {
        Some(pre) => pre,
        None => &mut *fin,
    };
    let mut screen = score(first, &pool)?;
    let known = r
        .hits
        .iter()
        .chain(&r.nearby)
        .map(|p| (p.id, p))
        .collect::<HashMap<_, _>>();
    let have = pool.iter().map(|p| p.id).collect::<HashSet<_>>();
    let seeds = order(&screen)
        .into_iter()
        .take(OWN)
        .map(|i| pool[i])
        .chain(
            r.previous
                .iter()
                .take(BACK)
                .flat_map(|turn| turn.iter().take(BACK)),
        )
        .map(|p| (p.id, p.title.as_str()))
        .collect::<Vec<_>>();
    let near = neighbours(&seeds, &known, &have)
        .into_iter()
        .map(|n| known[&n])
        .collect::<Vec<_>>();
    screen.extend(score(first, &near)?);
    pool.extend(near);
    let (ranked, scores) = if screened {
        let picked = picks(&screen, KEEP, FIRST);
        let fin = score(fin, &picked.iter().map(|&i| pool[i]).collect::<Vec<_>>())?;
        let mut scores = vec![None; pool.len()];
        for (&i, &s) in picked.iter().zip(&fin) {
            scores[i] = Some(s);
        }
        (cascade_order(&screen, &picked, &fin), scores)
    } else {
        (order(&screen), screen.into_iter().map(Some).collect())
    };
    let mut ids = ranked.iter().map(|&i| pool[i].id).collect::<Vec<_>>();
    let mut scores = ranked.iter().map(|&i| scores[i]).collect::<Vec<_>>();
    let taken = ids.iter().copied().collect::<HashSet<_>>();
    for p in r.hits.iter().filter(|p| !taken.contains(&p.id)) {
        ids.push(p.id);
        scores.push(None);
    }
    Ok(Ranked { ids, scores })
}

fn with_prior(mut scores: Vec<f32>, prior: &[f32]) -> Vec<f32> {
    for (s, p) in scores.iter_mut().zip(prior) {
        *s += p;
    }
    scores
}

pub fn run(args: &[String]) -> Result<()> {
    if !(2..=4).contains(&args.len()) {
        return Err(fail(
            "usage: hintweave-encode rerank MODEL_DIR REQUESTS [THREADS=2] [PRE_DIR]\n\
             MODEL_DIR holds a cross-encoder's model.onnx (logits out) and tokenizer.json.\n\
             REQUESTS is a JSON array of {\"history\": [oldest text, ...], \"question\": text, \"passages\": [text, ...], \"prior\": [number, ...]}; prior is optional and added to each stage's logit.\n\
             Or, for R11's full ranking, give \"hits\": [{\"id\", \"title\", \"text\", \"cosine\"}, ...] (the first stage's, best first), \"nearby\": the same for every other passage within 5 ids of a hit or of a previous pick, and \"previous\": [[{\"id\", \"title\"}, ...], ...] (this tool's first 3 ids at each earlier turn, latest first); the reply is {ids, scores}.\n\
             PRE_DIR, if given, holds an R12 pre-screen export: MODEL_DIR then scores only its best 24 passages plus the first 8.\n\
             Writes a JSON array with one {scores, order} per request to stdout; order lists passage indices, best first; a score is null where MODEL_DIR did not read the passage.\n\
             Environment: ORT_DYLIB_PATH=/absolute/path/libonnxruntime.so.1.24.4",
        ));
    }
    let threads = args.get(2).map_or(Ok(2), |value| value.parse::<usize>())?;
    if !(1..=32).contains(&threads) {
        return Err(fail("THREADS must be 1..32"));
    }
    let requests: Vec<Request> = serde_json::from_reader(BufReader::new(File::open(&args[1])?))?;
    initialize_ort()?;
    let mut reranker = Reranker::load(Path::new(&args[0]), threads)?;
    let mut pre = args
        .get(3)
        .map(|dir| Reranker::load(Path::new(dir), threads))
        .transpose()?;
    let mut responses = Vec::with_capacity(requests.len());
    for (index, request) in requests.iter().enumerate() {
        let r = request;
        if !r.hits.is_empty() {
            let ranked = rank(r, &mut reranker, pre.as_mut())
                .map_err(|e| fail(format!("request {index}: {e}")))?;
            responses.push(Reply::Hits(ranked));
            continue;
        }
        let response = (|| {
            if !r.prior.is_empty() && r.prior.len() != r.passages.len() {
                return Err(fail("prior must have one value per passage"));
            }
            let Some(pre) = pre.as_mut() else {
                let scores = with_prior(
                    reranker.score(&r.history, &r.question, &r.passages)?,
                    &r.prior,
                );
                return Ok(Response {
                    order: order(&scores),
                    scores: scores.into_iter().map(Some).collect(),
                });
            };
            let screen = with_prior(pre.score(&r.history, &r.question, &r.passages)?, &r.prior);
            let picked = picks(&screen, KEEP, FIRST);
            let text = picked
                .iter()
                .map(|&i| r.passages[i].as_str())
                .collect::<Vec<_>>();
            let prior = picked
                .iter()
                .map(|&i| r.prior.get(i).copied().unwrap_or(0.0))
                .collect::<Vec<_>>();
            let fin = with_prior(reranker.score(&r.history, &r.question, &text)?, &prior);
            let mut scores = vec![None; r.passages.len()];
            for (&i, &s) in picked.iter().zip(&fin) {
                scores[i] = Some(s);
            }
            Ok(Response {
                order: cascade_order(&screen, &picked, &fin),
                scores,
            })
        })()
        .map_err(|e| fail(format!("request {index}: {e}")))?;
        responses.push(Reply::Passages(response));
    }
    let mut out = io::stdout().lock();
    serde_json::to_writer(&mut out, &responses)?;
    writeln!(out)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn order_is_best_first_and_keeps_ties_in_place() {
        assert_eq!(order(&[0.5, 2.0, 0.5, -1.0, 2.0]), [1, 4, 0, 2, 3]);
    }

    #[test]
    fn picks_take_the_best_then_the_first_stage_head_without_repeats() {
        let pre = [0.1, 5.0, 0.2, 4.0, 3.0];
        assert_eq!(picks(&pre, 2, 3), [1, 3, 0, 2]);
        assert_eq!(picks(&pre, 9, 2), [1, 3, 4, 2, 0]);
        assert_eq!(picks(&pre, 0, 9), [0, 1, 2, 3, 4]);
    }

    #[test]
    fn cascade_ranks_picked_by_final_score_then_the_rest_by_the_pre_screen() {
        let pre = [0.1, 5.0, 0.2, 4.0, 3.0];
        let picked = picks(&pre, 2, 1);
        assert_eq!(
            cascade_order(&pre, &picked, &[1.0, 3.0, 2.0]),
            [3, 0, 1, 4, 2]
        );
    }

    fn passage(id: i64, title: &str) -> Passage {
        Passage {
            id,
            title: title.into(),
            text: String::new(),
            cosine: 0.0,
        }
    }

    #[test]
    fn hint_takes_the_last_turns_first_articles_at_most_two() {
        let turns = |titles: &[&str]| {
            titles
                .iter()
                .map(|t| vec![passage(1, t)])
                .collect::<Vec<_>>()
        };
        assert_eq!(hint(&turns(&["a", "a", "b", "c"])), ["a", "b"]);
        assert_eq!(hint(&turns(&["a", "b", "c"])), ["a", "b"]);
        assert!(hint(&[]).is_empty());
    }

    #[test]
    fn neighbours_stay_in_the_article_and_within_reach() {
        let all = [
            passage(10, "a"),
            passage(12, "a"),
            passage(15, "a"),
            passage(16, "a"),
            passage(11, "b"),
            passage(30, "a"),
        ];
        let known = all.iter().map(|p| (p.id, p)).collect::<HashMap<_, _>>();
        let have = HashSet::from([10]);
        // 12 and 15 are within 5 ids of 10 in article a; 16 is 6 away; 11 is another article; 30 is far.
        assert_eq!(neighbours(&[(10, "a")], &known, &have), [12, 15]);
        // A second seed adds only what is new, and a seed's own id is never its neighbour.
        assert_eq!(
            neighbours(&[(10, "a"), (15, "a")], &known, &have),
            [12, 15, 16]
        );
    }

    #[derive(Deserialize)]
    struct Fixture {
        conversations: Vec<Expected>,
    }

    #[derive(Deserialize)]
    struct Expected {
        history: Vec<String>,
        question: String,
        passages: Vec<String>,
        input_ids: Vec<Vec<i64>>,
        token_type_ids: Vec<Vec<i64>>,
        logits: Vec<f32>,
    }

    /// The ONNX reranker must reproduce rerank.py's PyTorch logits on real evaluation turns. Write
    /// the fixture with `rerank.py parity CROSS_MODEL OUT_JSON EVAL_DIR...` and export the same
    /// checkpoint with experiments/quantize/export_reranker_onnx.py, then run with
    /// `HINTWEAVE_RERANKER_DIR=ONNX_DIR HINTWEAVE_RERANKER_PARITY_JSON=OUT_JSON`. Token ids must
    /// match exactly; logits differ only by the two implementations' arithmetic.
    #[test]
    #[ignore = "needs ORT_DYLIB_PATH, HINTWEAVE_RERANKER_DIR and HINTWEAVE_RERANKER_PARITY_JSON"]
    fn matches_the_python_reranker() {
        let folder = std::env::var_os("HINTWEAVE_RERANKER_DIR")
            .expect("set HINTWEAVE_RERANKER_DIR to the exported reranker folder");
        let path = std::env::var_os("HINTWEAVE_RERANKER_PARITY_JSON")
            .expect("set HINTWEAVE_RERANKER_PARITY_JSON to the rerank.py parity output");
        let fixture: Fixture =
            serde_json::from_reader(BufReader::new(File::open(path).unwrap())).unwrap();
        initialize_ort().unwrap();
        let mut reranker = Reranker::load(Path::new(&folder), 1).unwrap();
        let (mut worst, mut pairs) = (0.0_f32, 0);
        for expected in &fixture.conversations {
            let (query, passages) = reranker
                .tokens(&expected.history, &expected.question, &expected.passages)
                .unwrap();
            let (ids, types): (Vec<_>, Vec<_>) =
                passages.iter().map(|p| reranker.pair(&query, p)).unzip();
            assert_eq!(ids, expected.input_ids);
            assert_eq!(types, expected.token_type_ids);
            let scores = reranker
                .score(&expected.history, &expected.question, &expected.passages)
                .unwrap();
            assert_eq!(scores.len(), expected.logits.len());
            for (got, want) in scores.iter().zip(&expected.logits) {
                worst = worst.max((got - want).abs());
            }
            pairs += scores.len();
        }
        eprintln!(
            "reranker: largest logit gap {worst:.2e} over {pairs} pairs in {} conversations",
            fixture.conversations.len()
        );
        assert!(worst <= 1e-4, "reranker: logit gap {worst}");
    }
}
