## Representation learning

Representation learning is a part of machine learning where a model learns how to transform raw data into useful internal features, instead of relying on humans to manually design those features.

A representation is the way data is encoded for a model. For example:

An image can be represented as raw pixel values.
A sentence can be represented as a vector of numbers.
A user’s behavior can be represented as learned patterns of clicks, purchases, or preferences.

The goal of representation learning is to learn representations that make the main task easier, such as classification, prediction, clustering, or generation.

For example, in image recognition, an early layer of a neural network may learn simple features like edges and colors. Deeper layers may learn more abstract features like eyes, wheels, faces, or objects. The model is learning useful representations of the image automatically.

A simple way to think about it:



Representation learning teaches the model what features matter.

It is important because raw data is often messy, high-dimensional, or hard to use directly. Good representations can make models more accurate, more efficient, and better at generalizing to new examples.

Common examples include:



| Area        | Learned representation                         |
| ----------- | ---------------------------------------------- |
| Images      | Embeddings capturing shapes, textures, objects |
| Text        | Word or sentence embeddings                    |
| Audio       | Features for speech, tone, or sound patterns   |
| Graphs      | Node embeddings                                |
| Users/items | Recommendation embeddings                      |


Deep learning is strongly connected to representation learning because neural networks often learn multiple levels of representation automatically. In older machine learning workflows, humans often had to manually engineer features; in representation learning, the model learns many of those features from data.

-------------------------------
-------------------------------

## Self-supervised learning
### learning with surrogated supervision

SSL tecniques  allow to learn only high-level semantic features through pretext tasks.
Il pretext task deve essere costruito in modo da spingere il modello ad imparare buone features.
Il pretext task permette di generare la labels  automaticamente.

SSL is a particular type of representation learning that enables learning good data representation from unlabelled dataset.
The main idea is construct supervisd tasks  out of unsupervised dataset. 

Self-supervised learning is a machine learning approach where a model learns useful representations from data without requiring human-provided labels.

Instead of giving the model examples like:

“This image contains a cat.”
“This email is spam.”
“This sentence is positive.”

we create a learning task directly from the data itself. The model is trained to predict one part of the data from another part, reconstruct missing information, compare related examples, or learn structure hidden inside the data.

A compact definition is:
Self-supervised learning is supervised learning where the labels are automatically generated from the input data.

That is why it is called self-supervised: the data provides its own training signal.

## 1. Why self-supervised learning matters

Traditional supervised learning depends on labeled datasets. For example, to train an image classifier, humans may need to label millions of images as “dog,” “cat,” “car,” “tumor,” “tree,” and so on.

That has several problems:

- First, labeling data is expensive. Some labels require expert knowledge, such as medical diagnosis, legal classification, satellite imagery interpretation, or scientific annotation.
- Second, labeled data is limited. The world contains far more unlabeled data than labeled data: text, images, audio, video, sensor logs, transaction records, code, medical scans, user behavior, and more.
- Third, manually chosen labels are often narrow. A label like “dog” tells the model something useful, but it does not tell the model about pose, lighting, fur texture, breed, background, object relationships, or visual similarity.

Self-supervised learning tries to solve this by letting the model learn from the raw structure of the data.

For example, instead of telling a model “this is a dog,” we might ask it to:

predict a missing word in a sentence;
predict the next word in a text;
reconstruct missing patches of an image;
learn that two augmented views of the same image are related;
predict future frames in a video;
match audio with corresponding video;
learn which code tokens usually appear together.

The model learns general-purpose representations that can later be reused for many downstream tasks.

##  2. The basic idea

Suppose we have a large amount of unlabeled text:
“The cat sat on the ___.”
We can hide a word and train the model to predict it:
Input: “The cat sat on the ___.”
Target: “mat.”
No human labeler needed to say that the correct answer is “mat.” The original sentence already contains the answer.
This is a self-supervised task.
Or take an image. We can remove part of the image and ask the model to reconstruct it.
Or take two crops of the same image. We can ask the model to recognize that they come from the same original image.
In all these cases, we define an artificial training objective from the data itself. This artificial task is often called a pretext task.
The idea is not necessarily that we care about the pretext task itself. We usually care about the representation the model learns while solving it.

## 3. Self-supervised learning and representation learning

Self-supervised learning is one of the most important methods for representation learning.
The connection is:
Self-supervised learning provides a way to learn representations from unlabeled data.
A model trained with self-supervision can learn embeddings that capture meaningful structure.
For example:

A text model may learn that “doctor,” “hospital,” “diagnosis,” and “patient” are related.
An image model may learn that wheels, headlights, and roads often appear with cars.
An audio model may learn phonetic and speaker-related patterns.
A code model may learn syntax, function names, variable usage, and common programming idioms.
A video model may learn motion, object permanence, and temporal continuity.

These learned representations can then be used for classification, retrieval, generation, clustering, recommendation, anomaly detection, or transfer learning.

## 4. How self-supervised learning differs from supervised learning

In supervised learning, the training data usually looks like this:

Input	Human label
Image	“cat”
Email	“spam”
Sentence	“positive sentiment”
X-ray	“pneumonia”

The model learns to map inputs to externally provided labels.

In self-supervised learning, the training data might look like this:

Input	Automatically generated target
Sentence with masked word	Original missing word
Image with hidden patch	Original patch
Two crops of same image	Same-source relationship
Previous words	Next word
Video frames	Future frame
Corrupted data	Clean original data

The target is derived automatically from the original data.

So self-supervised learning still uses a training signal, but that signal does not come from manual annotation.

5. How self-supervised learning differs from unsupervised learning

Self-supervised learning is often described as a kind of unsupervised learning because it does not require manually labeled data. But technically, it is different from classical unsupervised learning.

Traditional unsupervised learning often tries to discover structure directly, such as:

clustering similar examples;
reducing dimensionality;
estimating a probability distribution;
finding latent factors.

Examples include k-means clustering, PCA, Gaussian mixture models, and some forms of topic modeling.

Self-supervised learning creates a supervised-style prediction problem from unlabeled data.

For example:

“Given this corrupted input, predict the original input.”

or:

“Given this context, predict the missing part.”

So the difference is:

Type	Uses human labels?	Has a prediction target?	Example
Supervised learning	Yes	Yes	Predict class label
Unsupervised learning	No	Usually not explicit	Cluster data
Self-supervised learning	No	Yes, generated from data	Predict missing word

Self-supervised learning sits between supervised and unsupervised learning. It uses the mechanics of supervised learning but avoids manual labels.

6. Main families of self-supervised learning

There are several major types.

6.1 Predictive self-supervised learning

Here, the model predicts missing, hidden, future, or surrounding parts of the data.

Text example: next-token prediction

This is used in many language models.

Given:

“Machine learning is a branch of”

the model tries to predict:

“artificial”
then “intelligence”
then maybe “that,” and so on.

The model learns language structure by repeatedly predicting the next token.

This teaches grammar, facts, style, reasoning patterns, associations, and world knowledge encoded in text.

Text example: masked language modeling

A model receives:

“Paris is the capital of [MASK].”

and learns to predict:

“France.”

This kind of objective was famously used by BERT-style models.

The model learns bidirectional context: it can use words before and after the mask.

Image example: masked image modeling

An image is divided into patches. Some patches are hidden. The model learns to reconstruct the missing patches or predict their representations.

For example, if the visible parts show a dog’s face and background, the model may infer the missing fur, ears, or body shape.

This encourages the model to learn visual structure rather than merely memorize labels.

Video example: future prediction

Given several frames of a video, the model predicts future frames or future representations.

This teaches motion, object permanence, and temporal dynamics.

6.2 Contrastive learning

Contrastive learning teaches a model to bring related examples closer together in representation space and push unrelated examples apart.

A common image example works like this:

Take one image.
Create two different augmented versions of it, such as different crops, color changes, or rotations.
Feed both versions into the model.
Train the model so their embeddings are close.
Train embeddings from different images to be farther apart.

The model learns that superficial changes should not alter the underlying identity of the image.

For example, a dog photographed from slightly different crops is still the same dog image. A useful representation should preserve semantic content while ignoring irrelevant variation.

A simple contrastive objective says:

Similar things should have similar embeddings.
Different things should have different embeddings.

Contrastive learning has been important in computer vision, audio, multimodal learning, and retrieval systems.

Positive and negative pairs

Contrastive learning often uses:

positive pairs: two views of the same or related item;
negative pairs: views from different items.

Example:

Pair type	Example
Positive	Two crops of the same image
Positive	An image and its caption
Positive	Audio and matching video
Negative	Image of a dog and image of a car
Negative	Caption for a different image

The model learns an embedding space where related objects are close together.

6.3 Reconstruction-based learning

In reconstruction-based self-supervision, the model receives corrupted or incomplete data and learns to recover the original.

Examples:

Autoencoders reconstruct input data from a compressed representation.
Denoising autoencoders reconstruct clean data from noisy data.
Masked autoencoders reconstruct missing parts of images.
Speech models reconstruct masked audio segments.
Graph models reconstruct missing edges or node attributes.

This forces the model to capture the important structure needed to recreate the input.

However, reconstruction can sometimes focus too much on low-level details. For example, in images, reconstructing exact pixels may encourage the model to learn texture and color rather than high-level semantics. Different methods handle this by reconstructing higher-level features instead of raw pixels.

6.4 Generative self-supervised learning

Generative models often use self-supervised objectives.

A language model trained to predict the next token is self-supervised and generative. It learns to generate text by modeling the probability of sequences.

Other examples include:

image generation models;
audio generation models;
code generation models;
video generation models;
multimodal models that generate text from images or images from text.

The key idea is that the model learns the structure of the data distribution.

For language, it learns:

Given the previous tokens, what token is likely next?

For images, it may learn:

Given noise and a conditioning signal, what image structure is likely?

For audio, it may learn:

Given previous sound patterns, what waveform or representation should follow?

6.5 Multimodal self-supervised learning

Multimodal learning uses multiple kinds of data together: text, images, audio, video, code, sensor data, and so on.

A self-supervised multimodal task might ask:

Does this caption match this image?
Does this audio match this video?
Which text description corresponds to this image?
Which video clip corresponds to this narration?
Which medical report corresponds to this scan?

For example, with image-text data, the model can learn that an image of a beach and the caption “a person walking along the shore” belong together. No one needs to label the image as “beach,” “person,” or “shore”; the pairing itself provides the training signal.

This is very powerful because real-world data often comes naturally paired:

images and captions;
videos and subtitles;
products and descriptions;
medical images and reports;
code and comments;
webpages and text;
speech and transcripts.
7. Pretext tasks

A pretext task is the artificial task used to train the model in self-supervised learning.

The pretext task is not always the final task we care about. It is a way to force the model to learn useful structure.

Examples of pretext tasks:

Data type	Pretext task
Text	Predict next word/token
Text	Predict masked word
Image	Predict missing patch
Image	Determine whether two crops come from the same image
Audio	Predict masked audio segment
Video	Predict future frames
Graph	Predict missing edges
Code	Predict masked code token
Multimodal	Match image and caption

A good pretext task should require the model to learn meaningful patterns that transfer to useful downstream tasks.

For example, predicting a missing word requires understanding syntax and semantics. Predicting a missing image patch may require understanding object shape and spatial context.

A poor pretext task might be too easy or encourage shallow shortcuts.

8. Downstream tasks

After self-supervised pretraining, the learned model can be adapted to downstream tasks.

A downstream task is the actual task we care about, such as:

sentiment analysis;
object detection;
image classification;
disease diagnosis;
speech recognition;
document retrieval;
recommendation;
fraud detection;
code completion;
question answering.

The usual workflow is:

Collect a large amount of unlabeled data.
Train a model using a self-supervised objective.
Reuse the learned representation.
Fine-tune or adapt the model on a smaller labeled dataset.

This is powerful because the expensive labeled data is only needed at the later stage, and often much less of it is required.

9. Pretraining and fine-tuning

Self-supervised learning is often used for pretraining.

During pretraining, the model learns broad patterns from large unlabeled datasets.

Then, during fine-tuning, the model is trained on a specific task.

For example:

Language model example

Pretraining:

Train on huge amounts of text by predicting the next token.

Fine-tuning:

Adapt the model to answer questions, summarize documents, classify sentiment, translate text, or follow instructions.

Medical imaging example

Pretraining:

Train on many unlabeled scans by predicting missing regions or learning image similarities.

Fine-tuning:

Use a smaller labeled dataset to detect a specific disease.

Speech example

Pretraining:

Train on large amounts of raw audio by predicting masked speech representations.

Fine-tuning:

Use transcribed speech to build a speech recognition system.

This pretrain-then-adapt pattern is one of the most important reasons self-supervised learning became so influential.

10. Embeddings in self-supervised learning

A central output of self-supervised learning is often an embedding.

An embedding is a vector representation of an object, such as a word, sentence, image, audio clip, user, product, or document.

For example:

“king” → [0.21, -0.84, 0.13, ...]
image of a dog → [1.42, 0.07, -0.55, ...]

The numbers themselves are not usually interpretable one by one. But their geometry matters.

Similar items should have nearby embeddings.

For example:

“cat” and “dog” may be close.
“doctor” and “hospital” may be close.
images of bicycles may cluster together.
songs with similar acoustic structure may be near each other.
documents about tax law may be close.

Self-supervised learning can produce embeddings that are useful for:

search;
clustering;
recommendation;
classification;
anomaly detection;
retrieval-augmented generation;
similarity matching.

This is one reason self-supervised learning is so important in modern AI systems.

11. Examples by domain
11.1 Natural language processing

Self-supervised learning has been especially successful in NLP.

Language is naturally sequential, so it provides many self-supervised objectives.

Next-token prediction

Given previous tokens, predict the next token.

Example:

Input: “The stock market fell after”
Target: “investors”

This is used in autoregressive language models.

The model learns by seeing billions or trillions of tokens. It gradually captures grammar, facts, style, discourse structure, reasoning patterns, and common associations.

Masked language modeling

Given a sentence with missing words, predict the missing words.

Example:

“The patient was treated with [MASK].”

The model might predict:

“antibiotics”

This teaches the model to use surrounding context.

Sentence relationship tasks

Some older self-supervised methods trained models to determine whether two sentences followed each other or whether they were related. These tasks were useful historically, though many modern systems rely more on token prediction or contrastive objectives.

11.2 Computer vision

Images do not have an obvious sequence like text, so self-supervised vision methods have used many different strategies.

Examples include:

Image rotation prediction

The model sees a rotated image and predicts the rotation angle.

This forces it to understand object orientation. However, it can also encourage shallow cues, so it is less central today than contrastive and masked methods.

Jigsaw puzzles

The model receives shuffled image patches and tries to put them in the correct order.

This encourages understanding of spatial structure.

Contrastive image learning

The model learns that two augmented versions of the same image should have similar embeddings.

This became a major approach because it produced strong visual representations.

Masked image modeling

The model sees only part of an image and reconstructs or predicts the missing parts.

This is inspired partly by masked language modeling.

11.3 Speech and audio

Speech has rich structure but labeled transcripts are expensive.

Self-supervised speech models can train on raw audio by:

masking parts of the audio and predicting them;
learning discrete speech units;
predicting future audio representations;
contrasting true future audio against distractors.

This helps with:

speech recognition;
speaker identification;
emotion recognition;
audio classification;
low-resource language processing.

The benefit is especially large for languages where transcribed data is scarce but raw audio is available.

11.4 Video

Video adds time, motion, and causality.

Self-supervised video tasks include:

predicting future frames;
ordering shuffled frames;
matching audio to video;
predicting motion;
detecting whether clips are temporally aligned;
learning consistency across adjacent frames.

Video self-supervision can teach models about:

object motion;
physical continuity;
scene dynamics;
human actions;
temporal events.

This is difficult but valuable because labeling video is expensive and time-consuming.

11.5 Graphs

Graphs appear in social networks, molecules, recommendation systems, citation networks, fraud networks, and knowledge graphs.

Self-supervised graph learning may involve:

predicting missing edges;
predicting masked node attributes;
contrasting subgraphs;
predicting graph-level properties;
reconstructing local neighborhoods.

For example, in a molecule graph, atoms are nodes and chemical bonds are edges. A model can learn chemical representations by predicting masked atoms or bond structures.

In a social graph, the model can learn user embeddings by predicting relationships or neighborhood patterns.

11.6 Code

Code is highly structured, so self-supervised learning works well.

Pretext tasks include:

predict the next token;
predict masked code tokens;
generate docstrings from code;
generate code from comments;
detect corrupted code;
predict variable usage;
learn abstract syntax tree structure.

A code model can learn syntax, APIs, naming conventions, programming patterns, and common bugs.

12. Contrastive learning in more detail

Contrastive learning deserves special attention because it is one of the most influential self-supervised ideas.

Imagine we want an image encoder that maps images to vectors.

We take an image of a dog.

Then we create two augmented versions:

crop 1: dog’s face;
crop 2: dog with slightly changed color and brightness.

The model should produce embeddings that are close:

embedding(crop 1) ≈ embedding(crop 2)

Now compare this with an image of a truck:

embedding(dog crop) should be far from embedding(truck image)

The model learns invariances.

An invariance is something the model should ignore.

For example, for object recognition, the model should often ignore:

small changes in lighting;
cropping;
background variation;
small rotations;
color changes;
camera noise.

But it should preserve important semantic information:

object identity;
shape;
category;
scene type;
action;
meaningful structure.

The tricky part is choosing augmentations. If augmentations are too weak, the model learns little. If they are too strong, they may destroy important information.

For instance, color changes might be fine for recognizing dogs but harmful for tasks where color is meaningful, such as identifying ripe fruit or detecting skin conditions.

13. Negative samples and their issues

Many contrastive methods use negative samples: examples that are supposed to be different.

But negatives can be tricky.

Suppose the model treats two different images as negatives:

image A: golden retriever;
image B: another golden retriever.

They are technically different images, but semantically similar. Pushing them far apart may be undesirable if the downstream task is dog breed recognition.

This is called a false negative problem.

Also, contrastive learning often benefits from large batch sizes or memory banks because the model needs many negatives to learn a good embedding space.

Some newer methods reduce or avoid explicit negatives by using architectural tricks, teacher-student models, clustering, or redundancy-reduction objectives.

14. Masked modeling in more detail

Masked modeling is another central self-supervised strategy.

The basic pattern is:

Hide part of the input.
Give the remaining context to the model.
Train it to predict the hidden part.

This works well in text because missing words often require semantic understanding.

Example:

“The chef sliced the bread with a [MASK].”

Likely answer:

“knife.”

The model needs to understand the relationship between chef, sliced, bread, and tool.

In images, masked modeling is more complex. If we hide a patch of sky, many possible patches could fit. The model may not need deep semantic understanding to reconstruct blue pixels. But if we hide large regions or ask the model to predict higher-level representations, it can learn more useful visual structure.

Masked modeling is attractive because it does not require defining positive and negative pairs. It simply uses the input itself.

15. Autoregressive learning

Autoregressive learning predicts data one step at a time.

In text:

Predict the next token from previous tokens.

In audio:

Predict the next waveform segment or audio token.

In images:

Predict pixels, patches, or tokens in a sequence.

An autoregressive model factorizes a sequence probability like this:

P(x₁, x₂, x₃, ..., xₙ)
= P(x₁) × P(x₂ | x₁) × P(x₃ | x₁, x₂) × ... × P(xₙ | x₁, ..., xₙ₋₁)

In plain language:

The probability of the whole sequence is broken into a chain of next-step predictions.

This is powerful because any sequence can provide training examples. Every sentence becomes many prediction tasks.

For example:

“The dog chased the ball.”

Training examples:

Context	Target
“The”	“dog”
“The dog”	“chased”
“The dog chased”	“the”
“The dog chased the”	“ball”

This is one of the reasons large language models can learn from massive text corpora.

16. Autoencoders and self-supervision

Autoencoders are closely related to self-supervised learning.

An autoencoder has two parts:

Encoder: compresses input into a representation.
Decoder: reconstructs the input from that representation.

The model is trained so that:

reconstructed input ≈ original input

For example, an image goes into the encoder, becomes a vector, and the decoder tries to reconstruct the original image.

A regular autoencoder can learn useful compressed representations, but if it is too powerful, it may simply learn to copy the input.

A denoising autoencoder makes the task harder:

Corrupt the input with noise.
Ask the model to reconstruct the clean original.

This forces the model to learn stable structure.

Masked autoencoders are a modern version of this idea: hide large portions of the input and reconstruct them.

17. Teacher-student self-supervised learning

Some self-supervised methods use two networks:

a student network;
a teacher network.

The student tries to match the teacher’s output under different views or augmentations of the same data.

Often the teacher is updated as a moving average of the student, rather than trained independently.

This can stabilize learning and avoid the need for explicit labels.

Example:

Create two views of the same image.
Feed one view to the teacher.
Feed another view to the student.
Train the student to match the teacher’s representation.

This encourages consistent representations across transformations.

18. Avoiding collapse

A major challenge in self-supervised learning is representation collapse.

Collapse happens when the model maps every input to the same representation.

For example:

image of dog → [0, 0, 0]
image of car → [0, 0, 0]
image of tree → [0, 0, 0]

This technically makes some objectives easy. If the objective only says “make two views of the same image similar,” the model can make all images identical. But that representation is useless.

Different methods avoid collapse in different ways:

contrastive methods push different examples apart;
clustering methods require balanced assignments;
teacher-student methods use stop-gradient and asymmetry;
redundancy-reduction methods encourage different dimensions to carry different information;
masked prediction methods make collapse less attractive by requiring reconstruction or prediction.

Avoiding collapse is one of the central design problems in self-supervised learning.

19. Transfer learning

Self-supervised learning is strongly connected to transfer learning.

The model first learns general knowledge from a large unlabeled dataset. Then that knowledge transfers to a more specific task.

Example:

A model pretrained on millions of unlabeled medical images may learn general anatomy, tissue patterns, scan structure, and imaging artifacts.

Then it can be fine-tuned to detect a rare disease with far fewer labeled examples than would otherwise be needed.

This is useful because many real-world tasks have limited labels but abundant unlabeled data.

20. Foundation models and self-supervision

Many modern foundation models rely heavily on self-supervised learning.

A foundation model is a large model trained on broad data that can be adapted to many tasks.

Self-supervision is central because foundation models need massive amounts of training data. Manually labeling all that data would be impossible.

Examples of self-supervised training signals include:

predicting next text tokens;
predicting masked tokens;
matching images with captions;
predicting masked image patches;
learning audio representations from raw speech;
learning code continuation;
aligning multiple modalities.

The basic recipe is:

large model + large unlabeled or weakly structured data + self-supervised objective = reusable general representation

This does not mean labels are irrelevant. Many systems later use supervised fine-tuning, preference learning, human feedback, or task-specific labeled data. But self-supervised pretraining often provides the foundation.

21. Why it works

Self-supervised learning works because real-world data is highly structured.

Text is not random. Words follow grammar and meaning.

Images are not random. Pixels form edges, textures, objects, and scenes.

Audio is not random. Sound waves contain rhythm, phonemes, speakers, instruments, and environmental structure.

Video is not random. Frames follow physical and temporal continuity.

Graphs are not random. Connections reveal relationships and roles.

When a model is forced to predict missing or related parts of data, it must learn some of that structure.

A model predicting the next word repeatedly must learn language patterns. A model matching images and captions must learn visual-semantic relationships. A model predicting missing image patches must learn spatial structure.

The task is artificial, but the learned structure is real.

22. Benefits of self-supervised learning
22.1 Less need for labeled data

This is the most obvious benefit. The model can learn from huge unlabeled datasets.

22.2 Better generalization

Because the model learns broad structure rather than a narrow label mapping, it may transfer better to new tasks.

22.3 Better use of raw data

Organizations often have large amounts of unlabeled data: logs, documents, images, audio, sensor data, and records. Self-supervised learning can extract value from it.

22.4 Useful embeddings

Self-supervised models often produce high-quality embeddings for search, retrieval, clustering, and recommendation.

22.5 Strong performance with fewer labels

After pretraining, fine-tuning may require much less labeled data.

22.6 Applicability across domains

The same general idea works for text, vision, audio, video, code, graphs, biology, robotics, and tabular data, although the best objective differs by domain.

23. Limitations and challenges

Self-supervised learning is powerful, but not magic.

23.1 The pretext task may not match the downstream task

A model can become good at the self-supervised objective without learning the features needed for the final task.

For example, reconstructing pixels may not produce the best representation for object classification.

23.2 It can learn shortcuts

A model may exploit superficial patterns.

For example, if solving a rotation task, it may learn low-level image boundary artifacts rather than object orientation.

23.3 It needs large compute

Many successful self-supervised systems are trained on very large datasets with large models, which can be expensive.

23.4 Data quality matters

Self-supervised learning learns from the data it sees. If the data is biased, noisy, duplicated, toxic, outdated, or unrepresentative, the learned model may inherit those problems.

23.5 Evaluation is difficult

Because the model is not trained directly for one final task, evaluating representation quality can be complicated. A representation may be excellent for one downstream task and poor for another.

23.6 Risk of representation collapse

As mentioned earlier, some objectives can lead to useless constant representations if not designed carefully.

23.7 Not always label-free in practice

The pretraining stage may not require labels, but downstream adaptation often still uses labels. Also, some datasets contain weak labels, metadata, captions, or human-generated text, so the boundary between self-supervised, weakly supervised, and supervised learning can blur.

24. Self-supervised learning versus semi-supervised learning

These are often confused.

Self-supervised learning uses unlabeled data to create its own training task.

Semi-supervised learning uses a small amount of labeled data plus a large amount of unlabeled data.

Example of semi-supervised learning:

1,000 labeled images;
1,000,000 unlabeled images;
train using both.

Self-supervised learning can be part of a semi-supervised pipeline. For example:

Pretrain with self-supervision on unlabeled images.
Fine-tune with a small labeled dataset.

So the distinction is:

Approach	Main idea
Self-supervised learning	Generate labels from the data itself
Semi-supervised learning	Combine labeled and unlabeled data
Supervised learning	Use human-provided labels
Unsupervised learning	Find structure without explicit prediction targets
25. Self-supervised learning versus weak supervision

Weak supervision uses imperfect, noisy, or indirect labels.

Examples:

labels from heuristics;
labels from metadata;
labels from user behavior;
labels from search queries;
labels from captions;
labels from rules;
labels from another model.

Self-supervised learning, by contrast, usually constructs the target from the input itself.

But the distinction can blur. For example, image-caption training may use naturally occurring text written by humans. Is that self-supervised, weakly supervised, or multimodal supervision? Different researchers may describe it differently.

The practical point is that both approaches reduce dependence on carefully hand-labeled datasets.

26. Practical pipeline

A typical self-supervised workflow looks like this:

Collect unlabeled data
For example, images, text, audio, logs, or sensor data.
Choose a pretext task
For text, maybe next-token prediction. For images, maybe contrastive learning or masked image modeling.
Train an encoder or model
The model learns representations by solving the self-supervised task.
Evaluate the representation
Use linear probing, fine-tuning, retrieval quality, clustering quality, or downstream task performance.
Adapt to downstream tasks
Fine-tune the model or use embeddings directly.
Deploy and monitor
Check performance, bias, drift, and failure cases.
27. Linear probing

A common way to evaluate learned representations is linear probing.

The idea:

Train a self-supervised encoder.
Freeze the encoder.
Train a simple linear classifier on top of its embeddings.
Measure performance.

If a simple classifier performs well, the representation probably contains useful information in an accessible form.

For example, if frozen image embeddings allow a linear classifier to distinguish cats, dogs, cars, and trees, then the self-supervised model has learned meaningful visual features.

Linear probing is useful because it separates representation quality from full model fine-tuning.

28. Fine-tuning

Another evaluation method is full fine-tuning.

Instead of freezing the pretrained model, we continue training it on a labeled downstream task.

Fine-tuning usually gives better performance than linear probing, but it is less pure as a representation test because the model can adapt its internal features during fine-tuning.

Both are useful:

Method	Encoder frozen?	What it measures
Linear probing	Yes	How useful the learned representation already is
Fine-tuning	No	How well the pretrained model can adapt
Embedding retrieval	Yes, usually	Similarity quality
Clustering	Yes, usually	Whether natural groups emerge
29. Data augmentation

Data augmentation is especially important in contrastive self-supervised learning.

For images, augmentations may include:

random cropping;
color jittering;
grayscale conversion;
blur;
rotation;
flipping;
noise.

For audio:

time masking;
frequency masking;
pitch shifting;
noise injection;
cropping.

For text:

token masking;
sentence cropping;
paraphrasing;
dropout;
back-translation, though this is more complex.

The augmentation defines what the model should treat as irrelevant variation.

For example, if two differently cropped versions of the same image are treated as equivalent, the model learns crop invariance.

But this has to be chosen carefully. In medical imaging, small visual details may be diagnostically important. In document analysis, removing layout may hurt. In audio, pitch changes may alter speaker or emotion information.

So augmentation is not just a technical trick. It encodes assumptions about the task.

30. Loss functions

Self-supervised learning depends heavily on the training objective, or loss function.

Common types include:

Prediction loss

Used when predicting missing or future parts.

Example:

cross-entropy loss for predicting tokens;
mean squared error for reconstructing continuous values;
perceptual loss for image reconstruction;
masked prediction loss for hidden features.
Contrastive loss

Used to bring positive pairs closer and negative pairs farther apart.

A common idea is:

maximize similarity between matching pairs and minimize similarity between non-matching pairs.

Reconstruction loss

Used in autoencoders and masked models.

The model is penalized when reconstructed data differs from original data.

Distillation-style loss

Used in teacher-student methods.

The student is penalized when its representation differs from the teacher’s representation.

Redundancy-reduction loss

Used to prevent representation dimensions from all learning the same thing. The model is encouraged to produce informative but non-redundant features.

31. A simple example

Imagine you have 10 million unlabeled product images and only 10,000 labeled examples.

You want to classify products into categories: shoes, bags, watches, shirts, headphones, and so on.

A purely supervised model trained on 10,000 labels may not generalize well.

A self-supervised approach:

Take the 10 million unlabeled product images.
Train an image encoder using contrastive learning.
The model learns product shapes, textures, angles, backgrounds, and visual similarities.
Fine-tune the encoder on the 10,000 labeled images.
The classifier performs better because the encoder already understands product imagery.

The labels are still useful, but the model does not have to learn everything from them.

32. Another example: documents

Suppose a company has millions of internal documents but only a small labeled dataset for document classification.

Self-supervised pretraining can use tasks like:

predict masked words;
predict next sentence;
learn document embeddings;
contrast different sections of the same document;
predict metadata-like structure.

The resulting model can then support:

semantic search;
topic clustering;
document classification;
duplicate detection;
summarization;
recommendation;
compliance review.
33. Another example: fraud detection

Fraud labels are often rare and delayed. But transaction data is abundant.

Self-supervised learning might train a model to:

predict masked transaction fields;
learn user behavior sequences;
detect unusual deviations from learned patterns;
contrast normal and perturbed transaction histories;
predict future behavior from past behavior.

The learned representation can help downstream fraud models, especially when labeled fraud examples are scarce.

This kind of use requires care because fraud patterns change over time, and models can learn biases or stale behavior patterns.

34. The role of scale

Self-supervised learning often improves with scale.

More data can expose the model to more variation. Larger models can capture more complex patterns. Longer training can improve representation quality.

This is especially clear in language modeling, where next-token prediction over very large corpora can produce surprisingly broad capabilities.

But scale is not enough by itself. The model also needs:

good architecture;
suitable objective;
high-quality data;
careful optimization;
evaluation;
alignment with downstream use.

Large self-supervised models can learn impressive patterns, but they can also learn undesirable patterns from the data.

35. Architectures used in self-supervised learning

Self-supervised learning is not tied to one model architecture.

Common architectures include:

Transformers

Widely used in language, vision, audio, code, and multimodal learning. They are good at modeling relationships across tokens, patches, or sequence elements.

Convolutional neural networks

Historically important in vision. Still useful in some image and signal processing tasks.

Recurrent neural networks

Used historically for sequence data, though less dominant today than transformers.

Graph neural networks

Used for graph-structured data such as molecules, social networks, and knowledge graphs.

Autoencoders

Used for reconstruction, compression, denoising, and anomaly detection.

The self-supervised objective and the architecture work together. A transformer trained with next-token prediction learns differently from a graph neural network trained to predict missing edges.

36. Self-supervised learning in modern language models

Large language models are a prominent example of self-supervised learning.

The core pretraining task is often simple:

Given previous tokens, predict the next token.

For example:

“The capital of Italy is” → “Rome”

Repeated across enormous datasets, this teaches the model many things:

grammar;
syntax;
style;
factual associations;
reasoning patterns;
programming patterns;
dialogue conventions;
translation mappings;
domain-specific terminology.

However, next-token prediction alone does not automatically make a model helpful, truthful, safe, or aligned with user intent. Additional training and system design are often used afterward, such as instruction tuning and preference optimization.

So in modern language models, self-supervised learning often forms the base stage, not the whole training process.

37. Self-supervised learning in computer vision

In computer vision, self-supervised learning became especially useful because labeled image datasets are expensive and limited.

A self-supervised vision model may learn features that transfer to:

classification;
object detection;
segmentation;
image retrieval;
medical imaging;
satellite image analysis;
robotics.

For example, a model pretrained on unlabeled street images may later help with lane detection, object detection, pedestrian recognition, or scene understanding.

Vision self-supervision can be harder than text because images are spatial and continuous. There is no obvious equivalent of “next word.” That is why vision methods often rely on augmentations, masked patches, or image-text pairing.

38. Self-supervised learning in robotics

Robotics is an important area because robots produce large amounts of sensor data but labeled robot experience is expensive.

Self-supervised robotics tasks include:

predicting future sensor readings;
learning visual representations from camera streams;
predicting the effect of actions;
learning object affordances;
aligning vision, touch, and proprioception;
detecting novelty or anomalies.

For example, a robot might learn that pushing an object causes it to move, or that certain visual patterns correspond to graspable objects.

This can help robots learn from interaction rather than relying only on manually labeled datasets.

39. Self-supervised learning in biology and medicine

Self-supervised learning is also used in biology and healthcare.

Examples:

protein sequence modeling;
medical image representation learning;
electronic health record modeling;
genomic sequence modeling;
drug discovery;
molecular graph learning.

For protein sequences, a model can learn by predicting masked amino acids. This can reveal structural and functional patterns.

For medical imaging, unlabeled scans are more abundant than expert annotations. Self-supervised pretraining can improve performance when labeled disease data is limited.

In medicine, however, evaluation and validation are especially important. A model that learns useful-looking representations may still fail under distribution shifts, demographic differences, scanner differences, or clinical workflow changes.

40. Common intuition: compression

One way to understand self-supervised learning is through compression.

If a model can compress data well, it must understand some regularities in the data.

For example, to predict missing words, the model must capture language regularities. To reconstruct an image from partial information, it must capture visual regularities.

But compression alone is not always enough. A representation useful for reconstructing every pixel may not be ideal for recognizing object categories. Good self-supervised learning tries to learn the right kind of structure for later use.

41. Common intuition: invariance

Another key intuition is invariance.

A good representation should ignore irrelevant changes while preserving important information.

For example, for recognizing a dog, it should not matter much whether:

the image is slightly brighter;
the dog is shifted left;
the crop is slightly different;
the background changes.

But it should matter whether the object is a dog, a car, or a bird.

Contrastive learning uses augmentations to teach these invariances.

The hard part is deciding what is irrelevant. That depends on the downstream task.

42. Common intuition: prediction

A third intuition is prediction.

To predict parts of the world, a model must learn structure.

A model that predicts the next word must learn language. A model that predicts future video frames must learn motion. A model that predicts missing graph links must learn relational structure.

Prediction is powerful because almost any data can be turned into a prediction problem.

43. Potential risks

Self-supervised learning can absorb undesirable patterns from raw data.

For example:

language models can learn stereotypes or misinformation from text;
vision models can learn dataset biases;
recommender systems can learn historical discrimination or popularity bias;
medical models can learn hospital-specific shortcuts;
fraud systems can learn patterns that decay over time.

Because self-supervised learning often uses large datasets, auditing the data and evaluating the model carefully are important.

Another risk is overconfidence. A pretrained representation may look strong on benchmarks but fail in a new environment.

44. A useful mental model

Think of self-supervised learning as giving a model a large number of puzzles.

For text:

“Guess the missing word.”

For images:

“Guess what is hidden.”

For contrastive learning:

“Recognize that these two distorted views come from the same original.”

For video:

“Predict what happens next.”

For multimodal data:

“Match the image with the correct caption.”

By solving millions or billions of these puzzles, the model builds internal representations of the data.

Those representations can then be reused for real tasks.

45. One-sentence summary

Self-supervised learning is a way to train models on unlabeled data by creating prediction tasks from the data itself, allowing the model to learn useful representations that can later be transferred to many real-world tasks.