# Shulrufer-Evaluation-of-system-prompts

**Does a system instruction help the model do the work?**
Give the same model the same questions twice, once with the instruction and once without it.
Compare the two answers against the original criteria for each question.

[![Open the empty evaluator in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/shulruferor-sudo/Shulrufer-Evaluation-of-system-prompts/blob/main/evaluate.ipynb) **[Use your dataset](https://colab.research.google.com/github/shulruferor-sudo/Shulrufer-Evaluation-of-system-prompts/blob/main/evaluate.ipynb)**

[Reproduce a published example in Colab](https://colab.research.google.com/github/shulruferor-sudo/Shulrufer-Evaluation-of-system-prompts/blob/main/examples/reproduce.ipynb) if you want to see a result first.
The example needs no model account or API key.

## Use your dataset

1. Open the empty evaluator in Colab and run its single cell.
   Sign in to Google if prompted.
2. Enter a direct HTTPS file URL or a file path visible to the runtime.
   Choose JSON Lines, a JSON array or a CSV table.
3. Enter your dataset's field names and select **Load dataset**.
   Review the first question, task count and number of requests before continuing.
4. Enter the exact system instruction, then select **Compare answers**.
   This step uses a model to answer and a separate model to review each criterion.
5. Open an answer to inspect its question, result, evidence and model requests.
   Download `report.html` and `run.json` from the displayed folder in Colab's Files panel before closing the runtime.

### What each row must provide

One row is one independent user task.
The names of the columns are yours.
A nested field such as `metadata.problem_id` is valid.

| Form field | Python argument | What the field contains |
| --- | --- | --- |
| Task ID field | `task_id_field` | A unique integer or nonempty string that identifies the task across runs. |
| Question field | `prompt_field` | The original user message, including any context the model needs to answer. Text and spacing are preserved. |
| Criteria field | `checks_field` | For the form, a written criterion, a list of criteria, or a mapping from names to criteria. Use JSON or JSONL for lists and mappings. A CSV cell represents one criterion. |
| Expected output | `expected_output_field` | The reference answer or expected result when the task uses one. Leave this blank in the form or pass `None` in Python when the criteria stand alone. |

The instruction is a separate input shared across rows.
The answering model receives the original question and, for one of the two answers, the instruction.
The reviewer sees the question, answer, one criterion and any supplied reference.
The reviewer does not receive the variant label or the other answer.

A dataset with executable tests needs its original grading method.
Use the Python interface below to supply that method.
The form treats criteria as text and never runs code from the selected file.

### What the comparison means

| Without the instruction | With the instruction | Result |
| --- | --- | --- |
| Fail | Pass | Improved |
| Pass | Fail | Regressed |
| Pass | Pass | Stable pass |
| Fail | Fail | Stable fail |
| Missing or incomparable evidence on either side | | Held |

Every comparison refers to one task, check and repeat.
A task with three criteria has three comparisons.
Inspect the individual changes before drawing conclusions.
A model can improve on one criterion and regress on another.
Repeats use fresh requests and alternate the order of the two versions.
They do not add new tasks.

### Model access and privacy

The form uses a configured chat endpoint or the model service on supported hosted Colab runtimes.
The latter needs access to two suitable text models and a compatible proxy.
Access, quota and model availability vary.
Use a fresh runtime and review the request count and your provider's charges before running a comparison.

For a compatible endpoint, set `EVAL_BASE_URL` including its API prefix, `EVAL_PERFORMER` and `EVAL_JUDGE` to two different model IDs, and `EVAL_API_KEY` when required.
Keep credentials in the runtime environment.
The service must accept chat completions, separate system and user messages, a temperature of zero and fresh conversations.
The report records the requested and returned identities.
Different IDs alone cannot prove independence or how a provider handles system instructions.

Use only material you can send to the provider.
The reports contain questions, answers, instructions, source locations and grading evidence.
Avoid URLs containing credentials and review reports before sharing them.

## Reproduce an example without a model

[Open the separate example](https://colab.research.google.com/github/shulruferor-sudo/Shulrufer-Evaluation-of-system-prompts/blob/main/examples/reproduce.ipynb) and run its one cell.
It installs the pinned evaluator in a temporary Python environment and retrieves the [DS-1000 questions](https://huggingface.co/datasets/xlangai/DS-1000/tree/5971d92ccc491efd513c72e5f80e1e97a07a269b) and [published Codex 002 answers](https://github.com/xlang-ai/DS-1000/blob/cddd24520f374c6cdf3497adf058467394f3cf0b/data/codex002-answers.jsonl).
Both files must match the recorded digests.
Each reference solution runs first under the same original tests.

| Task | What the user wants | Reference | Published answer |
| --- | --- | --- | --- |
| 11 | Remove timezone information while keeping the local time | Pass | Fail |
| 0 | Put table rows in a specified order | Pass | Pass |
| 21 | Select the column marked by a zero | Pass | Fail |
| 2 | Replace infrequent values in each column | Pass | Pass |
| 272 | Round values only in complete rows | Pass | Fail |

**Try task 21.**
Open its original question and compare the first row with the published answer.
A zero marks the desired category.
The answer selects a maximum, so it picks a one.
In task 0 the published solution uses different code from the reference and still produces the required order.

You should see **2 passes, 3 failures, 0 held and 0 model calls**, with all five references passing.
The example demonstrates repeatable grading of existing answers.
There was no system instruction comparison in this example.
Reproducing the verdicts is the goal.
Run IDs, timestamps and timings vary.

## Python interface

Install the [pinned source](https://github.com/shulruferor-sudo/Shulrufer-Evaluation-of-system-prompts/tree/f3c38403a75215f990a1c78e03753412fae16c2f) used by the notebooks with Python 3.11 to 3.13.

```sh
python -m pip install "standing-instruction-evals[colab,ds1000] @ https://codeload.github.com/shulruferor-sudo/Shulrufer-Evaluation-of-system-prompts/zip/f3c38403a75215f990a1c78e03753412fae16c2f"
```

The required input is a file location.
For a JSONL file called `tasks.jsonl` with columns called `id`, `question`, and `criteria`, use the following mapping.
The first operation loads the tasks, the second counts the reviews and the final operations call the configured models and save the results.

```python
from standing_instruction_evals import StandingInstructionEvaluation, configured_chat


study = StandingInstructionEvaluation.load(dataset_location="tasks.jsonl", task_id_field="id", prompt_field="question", checks_field="criteria", expected_output_field=None)

reviews = study.review_count(repeats=1)

chat, performer, judge = configured_chat()

report = study.compare_rubrics(system_instruction="Use only information supplied in the question.", chat=chat, performer=performer, judge=judge, repeats=1)

folder = report.save()
```

### Exact input and output types

The [function signatures](standing_instruction_evals/engine.py) and [return types](standing_instruction_evals/contracts.py) define the interface.
The public entry points validate arguments and return values at runtime.

| Operation | Result |
| --- | --- |
| `StandingInstructionEvaluation.load(...)` | A `Study` holding the source digest, field mapping and selected tasks. The default includes all rows. Supply `task_ids` as a tuple to select a specific order. |
| `study.compare_rubrics(...)` | A `Report` with an independent review request for every written criterion on each answer. |
| `study.compare(..., grader=...)` | A `Report` graded by your trusted Python function. The function receives a `Task` and answer text, then returns a nonempty dictionary mapping check names to `Decision` objects. |
| `study.replay(...)` | A `Report` using an answers file matched by task ID, with no paired changes. |
| `report.pairs()` | A list of `Change` records with task ID, repeat, check, before, after and outcome. |
| `report.summary()` | A `Summary` containing task, answer, check and model call counts, changes and available usage. |
| `report.label(check, labels)` | A `Calibration` comparing independent Boolean labels keyed by session ID with the grader's decisions. |
| `report.save()` | A `Path` to the directory containing the readable report and the complete JSON record. |

A decision requires supporting evidence and a verdict of `True`, `False` or `None` for held.
A malformed reviewer answer is held.
An invalid typed return, a missing required field or a provider transport failure stops the run.
Use reviewers who have not seen the model verdicts to collect independent labels.
Missing labels and undefined rates remain separate from passing and failing results.

The [DS-1000 adapter](standing_instruction_evals/ds1000.py) illustrates how to use native tests or compare live model outputs on the pinned Pandas tasks.
It requires Linux, GNU timeout and libseccomp.
It runs the original output tests and any required source-form test in a restricted process.
Use a disposable runtime without sensitive files for code execution.
Candidate code shares a process with its tests.
The other [review templates](standing_instruction_evals/rubrics.json) are available only by explicit selection through `template_grader`.

### Verify a checkout

After installing the dependencies, run the following commands in the repository.
The first uses scripted responses to test the interface.
The second downloads the original sources and executes the five tasks.

```sh
python -m doctest -v tests/interface.txt
python -m doctest -v tests/replay.txt
```

### Why these fields

Execution-based benchmarks such as [DS-1000](https://proceedings.mlr.press/v202/lai23b.html) and [ExeDS](https://arxiv.org/abs/2211.09374) show why the question, expected behavior and tests have different jobs.
The field names here are an interface choice.
A written rubric can stand alone, while a code task may require context, inputs, a reference and executable tests.
A passing example gives evidence about those particular cases.
It cannot establish general performance, unseen training data or a lasting improvement from an instruction.

See [credits](standing_instruction_evals/NOTICE) and [license](LICENSE).

<details>
<summary>Original repository setup commands</summary>

```sh
echo "# Shulrufer-Evaluation-of-system-prompts" >> README.md
git init
git add README.md
git commit -m "first commit"
git branch -M main
git remote add origin https://github.com/shulruferor-sudo/Shulrufer-Evaluation-of-system-prompts.git
git push -u origin main
```

</details>
