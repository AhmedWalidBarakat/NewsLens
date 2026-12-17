# NewsLens: Fake News classification

Final project: MLOps, end-to-end machine learning lifecycle
**Mohamed Barakat and Ahmed Barakat**, Honours Bachelor of Artificial Intelligence, Durham College

**Live app:** https://newslens-vfoikwnw4bjvjgsnss82ga.streamlit.app/

NewsLens reads a news article and scores how much its writing resembles the *unreliable* articles in the [Kaggle Fake News dataset](https://www.kaggle.com/c/fake-news/data). It judges writing style. It does not check facts.

![The NewsLens app](images/app.png)

## Results

Test set: 2,749 articles, kept separate from training by author.

| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|---|
| **Keras CNN (final model)** | **0.981** | **0.985** | **0.975** | **0.980** | **0.998** |
| TF-IDF + logistic regression | 0.959 | 0.951 | 0.962 | 0.956 | 0.994 |

![Model comparison](figures/model_comparison.png)
![Test results](figures/evaluation.png)

**Why the final model ignores headlines.** The headline + body model had the best validation score, but about 60% of reliable headlines end with "The New York Times" and no unreliable ones do. When we added that name to our invented test headlines, the scores for four of the five articles dropped from between 0.61 and 0.99 to below 0.01, even though the stories had not changed. The final model reads only the article body.

## The pipeline

| Stage | What we do | Where |
|---|---|---|
| Data preparation | Remove short, conflicting and duplicate articles (20,800 → 19,600) | `load_and_clean` |
| Exploration | Class balance, article length, most telling words | `plot_data`, `plot_top_words` |
| Splitting | Group related articles so that no author is in two splits | `make_groups`, `split_data` |
| Model selection and tuning | One baseline and seven Keras models, with three seeds for the two finalists | `compare_models`, `choose_model` |
| Training | Early stopping on validation AUC, tracked in MLflow | `train_model` |
| Evaluation | Test metrics, charts and the worst mistakes | `test_models`, `worst_mistakes` |
| Deployment | Streamlit web app | `app/streamlit_app.py` |
| Governance | Model card with metrics, intended use and limits | `app/model/model_card.json` |

## Run it

You need Python 3.10, 3.11 or 3.12. TensorFlow 2.16 does not support Python 3.13.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # Mac or Linux
pip install -r requirements.txt
```

**Notebook:** run `jupyter notebook NewsLens_FakeNews.ipynb`, then run all cells. Training every model takes about 15 minutes in total. Set `FULL_RUN = False` to train only the final model.

**Script:**
```bash
python NewsLens_FakeNews.py          # final model only, about 4 minutes
python NewsLens_FakeNews.py --full   # every model
```

The dataset downloads by itself. To use your own copy from Kaggle, save it as `data/train.csv`. Results can differ slightly between computers.

**MLflow:** after training, run the command below and open http://127.0.0.1:5000.
```bash
mlflow ui --backend-store-uri ./mlruns
```

![MLflow runs](images/mlflow.png)

**App:** use a separate virtual environment, because the app has its own smaller requirements file.
```bash
pip install -r app/requirements.txt
streamlit run app/streamlit_app.py
```

## Files

```
NewsLens_FakeNews.ipynb   training and evaluation
NewsLens_Review.ipynb     deployment checks, formatting tests and assignment checklist
NewsLens_FakeNews.py      the same pipeline as a script
requirements.txt          packages for training
app/                      web app, trained model and model card
figures/  results/        charts and tables made by the notebook
images/                   screenshots for this README
```

## Testing on current news

On Dec 17, 2026, we pasted each article into the live app without its headline, byline or captions. The score runs from 0 (reliable) to 1 (unreliable). The app read the first 400 words of each piece except the 396-word satire, which it read in full.

| Article (source, date) | Score | Model says | Does it make sense? |
|---|---|---|---|
| News · [Carney’s meetings on AI regulation](https://globalnews.ca/news/12195277/mark-carney-ai-regulations-anthropic-openai/) (Global News, Dec 16, 2026) | 1.000 | Looks like the unreliable articles | Surprising. The reporter quotes Carney directly and points out what Ottawa still hasn’t explained. |
| News · [Mild weather keeps Quebec ski hills closed](https://globalnews.ca/news/12194326/quebec-mild-december-weather-ski-hills-winter-activities/) (Global News, Dec 16, 2026) | 0.566 | Looks like the unreliable articles | We expected a lower score. The report names the ski hill and quotes people dealing with the lack of snow. |
| Sports · [Buffalo beats Calgary in overtime](https://www.nhl.com/news/calgary-flames-buffalo-sabres-game-recap-december-15-2026) (NHL.com, Dec 15, 2026) | 0.862 | Looks like the unreliable articles | Surprising for a game recap. It gives the score, the timing of the goals and quotes from both teams. |
| Opinion · [How the government handled BBC funding](https://www.theguardian.com/commentisfree/2026/dec/16/the-guardian-view-on-funding-the-bbc-a-botched-public-argument-has-jeopardised-trust) (The Guardian, Dec 16, 2026) | 1.000 | Looks like the unreliable articles | The editorial takes a clear position. That makes it different from a news report, but the score can’t tell us whether the argument is sound. |
| Satire · [CIA agent wears a Canadian spy pin](https://thebeaverton.com/2026/12/cia-agent-wears-canadian-foreign-spy-pin-whenever-he-travels/) (The Beaverton, Dec 10, 2026) | 0.973 | Looks like the unreliable articles | The story is made up for a joke, so the label fits. The model gave the same label to all four other pieces, though. |

The AI regulation report and the editorial both scored higher than the satire. Since all five got the same label, we tried five more publishers to see if the pattern held.

### Five more publishers

We used the same settings and pasted only the article bodies. NewsLens read all 119 words of the CBC report and the first 400 words of each of the other four.

| Article (source, date) | Score | Model says | Does it make sense? |
|---|---|---|---|
| [Michelle Bowman on inflation and interest rates](https://www.streetinsider.com/Reuters/Feds%2BBowman%2Bsays%2Bclosely%2Bwatching%2Binflation%2Bfor%2Bclues%2Bfor%2Bnext%2Brate%2Bmove/27482845.html) (Reuters via StreetInsider, Dec 16, 2026) | 0.862 | Looks like the unreliable articles | Surprising. The reporter quotes Michelle Bowman and explains what could affect the next rate decision. |
| [How fears about AI spread](https://apnews.com/article/83d3c16834d60f9d62fd783e3de51697) (Associated Press, Dec 16, 2026) | 0.021 | Looks like the reliable articles | This fits the reporting style. The story includes interviews with people who disagree about the risks. |
| [Proposed £150 household fee for the BBC](https://kiosknews.app/article/7de2ceb21acddf78) (BBC News via KioskNews, Dec 16, 2026) | 0.820 | Looks like the unreliable articles | It scored lower than the Guardian editorial on the same proposal (1.000), but both got the same label. |
| [UN panel on AI risks for children](https://indianexpress.com/article/technology/tech-news-technology/un-outlines-ais-potential-for-child-harm-in-new-report-11004686/lite/) (The New York Times via The Indian Express, Dec 14, 2026) | 0.899 | Looks like the unreliable articles | Surprising. The article explains the panel’s findings and mentions potential benefits as well as risks. |
| [Carney’s late disclosure fine](https://kiosknews.app/article/8100345457162376) (CBC News via KioskNews, Dec 16, 2026) | 0.756 | Looks like the unreliable articles | The report gives the amount of the fine and attributes the decision to the ethics watchdog. We expected a lower score. |

**What we found.** NewsLens put 9 of the 10 articles in the unreliable group at the 0.5 cutoff. Only the AP article landed in the reliable group. Even two reports about AI risks scored very differently (AP 0.021 and The New York Times 0.899).

The 98.1% accuracy came from the original test set. We picked these ten articles by hand and didn’t independently verify their claims, so the nine flags can’t tell us the model’s accuracy on current news.

### Did the live app reproduce the notebook?

Yes. On Dec 17, 2026, the five built-in examples got the same labels and scores to three decimal places in the notebook and the live app. Running the saved CNN again also reproduced all 2,749 test predictions, including its 51 mistakes.

### How much does formatting matter?

We kept the model and the 0.5 cutoff fixed. Each test started from the original article bodies. A false positive means NewsLens flagged an article the dataset labelled reliable.

| Change to the test articles | Labels that changed | False positives | Accuracy |
|---|---:|---:|---:|
| No change | 0 | 19 | 98.14% |
| Straight quotes and apostrophes | 88 | 91 | 95.82% |
| Hyphens instead of em dashes | 60 | 68 | 96.76% |
| Hyphens and adjusted quote spacing | 185 | 183 | 92.58% |
| First 100 words only | 260 | 237 | 90.29% |

The wording stayed the same in the punctuation tests. Yet changing dashes and quote spacing together raised false positives from 19 to 183. We also found that 1,252 of the 1,460 reliable test articles had headlines ending in either “The New York Times” or “Breitbart”. The CNN only reads the body, but publishers can still have distinctive writing and formatting habits.

Changing quotes and apostrophes left the AP and New York Times articles in their original groups. Formatting matters, but these checks don’t explain all nine flags. Our next test would use independently labelled recent reports from publishers kept out of training and compare false positives by publisher and topic.

[Run the checks and see the assignment checklist](NewsLens_Review.ipynb) using the training environment. The notebook loads the saved model without retraining. The live scores are recorded observations from Dec 17.

## Limits

- The model learned writing style, not truth. Our invented story about the moon leaving its orbit, written in calm newspaper language, gets a score of 0.015 (reliable).
- The training articles are from around the 2016 US election, so expect lower accuracy on recent news.
- It reads only the first 400 words of an article, in English.
- The labels come from the dataset. We did not check them, and some may be wrong.
- Authors are kept in one split, but the same publisher can be in both training and test.
- We saw test results during earlier versions of the project, so the test score may be slightly optimistic.

## Who did what

We are brothers and live together, so we worked on the whole project side by side rather than splitting it into parts.

## Use of AI tools

We used ChatGPT to review the assignment requirements, test the live app, run the follow-up checks and help write the review notebook and README. We also used Claude to review our work against the assignment requirements.

We trained the final models and produced the original test results on our own computer.

## References

- Dataset (link from the assignment, not loading as of Dec 17, 2026): https://www.kaggle.com/c/fake-news/data
- Public copy of the same dataset, used by our code: https://github.com/Sairamvinay/Fake-News-Dataset
- TensorFlow text classification: https://www.tensorflow.org/tutorials/keras/text_classification
- MLflow tracking: https://mlflow.org/docs/2.17.2/tracking.html
- Streamlit: https://docs.streamlit.io
