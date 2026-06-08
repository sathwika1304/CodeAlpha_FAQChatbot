from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

questions=[

"what is python",

"what is ai",

"who created python",

"what is machine learning"

]

answers=[

"Python is a programming language",

"AI means Artificial Intelligence",

"Python was created by Guido van Rossum",

"Machine learning allows systems to learn from data"

]

print("Type exit to stop")

while True:

    user=input("You: ")

    if user.lower()=="exit":

        break

    all_questions=questions+[user]

    cv=CountVectorizer()

    matrix=cv.fit_transform(
        all_questions
    )

    similarity=cosine_similarity(
        matrix[-1],
        matrix[:-1]
    )

    index=similarity.argmax()

    print(
        "Bot:",
        answers[index]
    )
