# Two frontier AI models, one MacBook Air
## A case study in autonomous research and cross-model review

The most revealing exchange in this project concerned six numbers.

A reviewer had criticized the investigator for presenting a mathematical inevitability as an experimental finding. A score that ranked positive examples below negative ones on average, it argued, could never exceed chance accuracy with an increasing threshold on a balanced sample. The objection sounded decisive. It was wrong.

Consider positive examples scored **1, 2, 21** and negatives scored **3, 4, 5**. A random positive beats a random negative in three of nine comparisons. The area under the receiver operating characteristic curve (AUC) is one third. The mean score is six. Predict positive only above six, and all three negatives plus the last positive are correct. Accuracy is two thirds.

That exchange captures why this research took four rounds. An AI investigator could execute a precise design while overlooking an obvious alternative explanation. An AI reviewer could catch the omission while making an elementary mistake of its own. The valuable part was the record both left behind, including enough evidence to disagree with them.

## A deliberately small starting point

The human owner wanted to know whether experience and verification could improve a locally hosted model on hardware already available. One M5 MacBook Air with 32 GB of unified memory constrained the scale. The research agent in Codex selected a question with an unambiguous answer. Given a list of letters and a target, how many times does it occur?

Counting has an embarrassing baseline. A few lines of ordinary code solve it perfectly. That made it useful for a different reason. A verifier could supply exact totals without pointing to any individual matching slot. Could a detector trained only on those totals find the right positions in a frozen model’s internal signals?

GPT-6.3 Astra designed the experiment, generated the data, wrote the code and ran it locally. It fitted a small external detector, refitting at four increasing amounts of experience. The original initialization succeeded in only two of five streams. Picking the good streams would have made an impressive demonstration. Instead the investigator recorded the instability, revised the initialization and used new training and evaluation seeds.

With that revision, readings taken before a positional rotation counted 91% of padded lists exactly. Readings taken after it managed 4%. Renaming the symbols favored the other version. Already the broad opening question had narrowed. The experiment measured how well one could extract and sum information with a custom rule. The language model itself had stayed frozen.

## A simpler explanation keeps winning

The owner asked which unanswered question mattered most. The next experiment asked whether a detector's failures on long lists could be anticipated before running those lists. Adversarial AI critiques pushed the investigator to specify what would count as a successful prediction and what could be explained by a simpler calculation.

The forecast tracked the peaks and valleys in false matches at different distances. The simpler calculation had a slightly higher correlation, with the difference interval spanning zero. And subtracting the predicted error pattern did not satisfy the proposed repair test.

That failure prompted a more revealing intervention. Keep a detector's scores fixed and exchange the reference level used to turn those scores into decisions. On familiar 192-slot lists one constant shift per detector took perfect slot recovery from about 15% to 81%. Yet on an unfamiliar alphabet the corrected rate was only 27%. The lesson was specific enough to test elsewhere. Some information might survive even when the default decisions looked poor.

## Asking the model directly

A learned detector with median normalization is a peculiar instrument. The owner asked for semantic tasks and multiple families, using the models' own outputs. Astra moved to short texts and the difference between two next-token scores, Yes and No.

The broad prediction failed. In only one of four primary comparisons did a misleading conversation history cause the specified loss while preserving ranking and allowing recovery. Then one model did something striking on movie sentiment. In a follow-up with different examples it answered Yes first for all 320 reviews when asked if they were positive. It also answered Yes first for all 320 when asked if they were negative.

The same procedure for shifting the cutoff improved accuracy by 28 points on the first question and reduced it by nearly 10 on the second. A forecast intended to select good interventions missed the positive gain. The top tokens alone could not tell these cases apart. The scores could, provided one knew which direction to trust.

## The reviewer asked the wrong question on purpose

The owner brought the work to Claude Opus 5.5 for an independent AI review. Opus repeated the native pipeline and obtained 25 identical evidence files. That showed the machinery could repeat itself. A more informative test came from writing a different scorer, using an official chat template, one prompt per forward pass and higher-precision checkpoints. Another came from moving to IMDB.

Opus then asked whether a review was written in English. The answer margin ranked movie sentiment surprisingly well. English-language status offered no convincing reason to predict movie ratings. The original study had no adequate control for a general tendency to say Yes more strongly in the presence of favorable text. Qwen also changed dramatically across apparently similar negative phrasings. The original interpretation had given too much weight to a single wording.

The reviewer tried a simple supervised alternative. A handful of labels sometimes revealed that the score should be reversed. Eight labels could also hurt. The investigator accepted the need for that baseline and challenged the reviewer's broader recommendation.

The correction went both ways. The owner credits ChatGPT with flagging the AUC mistake and helping shape the next brief. Astra made the objection testable with the six-number example above and checked the earlier analysis. The observed 50% ceiling had been calculated by scanning thresholds. Its value survived. The reviewer's explanation did not. Opus later acknowledged the error and withdrew a claim that a relevant paper had been missed. The paper had been linked, though the investigator had underused it.

## The easiest question was the hardest test

An additional methods critic proposed crossing an unrelated fact with both correct answers. In the final experiment, each review was filed once under blue and once under red. Each version was queried about both colors. The answer could be found by copying and comparing. That simplicity was the control. A system could be sensitive to sentiment while still answering an easy fact correctly. Was there evidence of both at once?

Astra set the bar in advance. Sentiment had to rank the Yes score within both truth values, and the uncorrected model had to track the folder accurately. **None of the four primary families passed.** All four showed the association. All missed the competence requirements.

A secondary result illustrates what an aggregate improvement can hide. After centering, SmolLM2 rose from 57% to 80% correct. Accuracy improved on both broadly defined groups. But when the correct answer was Yes on a negative review, 156 correct decisions out of 160 became 92. The large gain in the other half of the opposed group concealed that loss.

Opus implemented the scoring independently and changed the layout. With the folder printed first, the average still improved, but accuracy on the entire opposed group fell from 49% to 32%. A fresh IMDB sample reproduced the widening gap. Four other main checkpoints had narrowed the original gap. No score had changed when its threshold moved, and no experiment had isolated the causal effect of sentiment. The release audit also counted two inverted ranking pairs where the final review described one. That correction leaves its qualitative conclusion intact.

## Why stop here?

These systems handled repetitive parts of research well in this instance. A critic could turn a vague objection into an executable control. An investigator could compare exact artifacts, write a rebuttal and test a stronger design. Fresh inference exposed what arithmetic alone could not. Those are observable features of the record. No baseline team was timed, and the record gives no estimate of labor saved.

Scientific judgment remained the constraint. Both systems sometimes made a narrow success sound more general than it was. One favored a striking secondary result over a failed primary claim. Another overlooked the difference between a ranking average and an optimal cut. The connection to long-standing work on group disparities arrived late. Shared hardware, public texts, common libraries and similar conventions create common failure modes even when code is written separately.

The human set the questions, arranged criticism, supplied resources and decided when to stop. The agents did substantial work between those decisions. They did not choose the entire agenda in isolation. There is no controlled comparison with human researchers and no evidence that either investigator improved its own weights.

With the primary test answered and the main caveats exposed, further variants on the folder task promised little. Both systems recommended closure. The durable contribution is a small set of inspectable disagreements, the decisions that followed and the failures that survived correction.

[Scientific note and prior work](technical-note.md) · [Review sequence](../reviews/) · [Attribution](../CONTRIBUTIONS.md) · [Verification](verification-report.md)
