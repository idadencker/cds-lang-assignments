# Cultural Data Science (Language Analytics) Exam 2024:

This repository holds all the assignments for language analytics as part of the course Cultural Data Science 2024.


## Portfolio 1: Extracting linguistic features using SpaCy
This program contains a script that will extract linguistic information including the relative frequency of nouns, verbs,
adjectives, and adverbs per 10,000 words as well as the total number of unique person (PER), location (LOC), and
organisation (ORG) entities on text files from the Uppsala Student English Corpus (USE). The extracted linguistic
information for each subfolder is formatted to CSV and located in the out folder. Two plots are created. One visualising
the average relative frequencies by subfolder, and one visualising the avarge number of unique entities by subfolder.
The results are summarised and discussed.

## Portfolio 2: Classifying fake news data using logistic regression classifier and neural network classifier
This program contains scripts that will classify a fake news dataset as being 'real' or 'fake' using two different classifiers: a
logistic regression classifier and a Multi-Layer Perceptron (MLP) neural network classifier. The MLP classifier is an
architecturally more complex feedforward artificial neural network model, consisting of fully connected neurons, capable
of learning complex patterns and relationships within data.
Prior to classifying, the predictors (X labels) are vectorized using a term frequency–inverse document frequency (TF-IDF). Grid search
hyperparameter tuning is implemented to determine the model with the highest accuracy in predicting the label. Model
performance of both models are evaluated and scoring metrics are summarised.

## Portfolio 3: Query expansion with word embeddings
This program will use the gensim language model 'glove-wiki-gigaword-50' to extract the 10 most similar words to a
search term like the word 'dog', 'mother', 'love' etc., and apply it to a dataset containing 57.650 songs, to determine how
many percentage of a given artist's songs contains at least 1 of the 10 words.

## Portfolio 4: Emotion analysis with a pre-trained language model
This program contains a script that will load a csv file of all lines from all 8 seasons of the popular television show Game
of Thrones (GoT) to perform some computational text analysis. Using a pretrained sentiment analysis model, the
emotion-english-distilroberta-base, an emotion for each line is extracted being either anger, disgust, fear, joy, neutral,
sadness or surprise as well as a score ranging from 0-1 indicating the intensity of the extracted emotion.



