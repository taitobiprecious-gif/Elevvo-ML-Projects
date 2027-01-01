# Movie Recommendation System

Recommends movies a user hasn't seen yet, based on the ratings of users and movies with similar patterns. Built by Precious Atanda for the Elevvo Pathways Machine Learning internship (Level 2, Task 1).

## Results

Precision@K is the share of the top K recommended movies that the user rated 4 stars or higher in the test set.

| Model | Precision@5 | Precision@10 |
|---|---|---|
| **User-based filtering (20 neighbours)** | **0.3364** | **0.2811** |
| SVD (20 factors) | 0.3039 | 0.2592 |
| Item-based filtering, improved | 0.1425 | 0.1360 |
| Item-based filtering, first version | 0.0289 | 0.0404 |

User-based filtering performed best: about 1 in 3 of its top 5 recommendations was a movie the user rated highly.

![Precision@5 and Precision@10 for three of the models](movie_recommender_comparison.png)

*The chart shows the first version of item-based filtering.*

## How it works

1. **Build the user-item matrix** from 80,000 training ratings (943 users, 1,650 movies, 94.9% empty).
2. **Mean-centre the ratings** by subtracting each user's average, so strict and generous raters can be compared fairly.
3. **Recommend unseen movies** with three methods:
   - **User-based:** finds the 20 most similar users with cosine similarity.
   - **Item-based:** finds movies with rating patterns similar to those the user has rated.
   - **SVD:** uncovers hidden patterns in the ratings with matrix factorisation.
4. **Evaluate** on 20,000 test ratings, across the 456 test users who rated at least one movie 4 stars or higher.

## What I learned

The first item-based model mostly recommended obscure movies with very few ratings. Requiring at least 20 ratings per movie raised Precision@5 from 0.0289 to 0.1425.

## Limitations

- Movies a user never rated count as misses, even if they would have enjoyed them.
- The numbers of SVD factors were compared on the test set, so the SVD score may be slightly optimistic.
- The models were not compared with a simple "most popular movies" baseline.
- New users and new movies have no ratings, so the system cannot make personal recommendations for them.

## Run it yourself

1. Download the [MovieLens 100K dataset](https://grouplens.org/datasets/movielens/100k/). It is not included here because its licence restricts redistribution.
2. Put `u1.base`, `u1.test` and `u.item` in the same folder as the notebook.
3. Install the packages: `pip install numpy pandas matplotlib seaborn scikit-learn scipy notebook`
4. Open `Movie_Recommendation_System.ipynb` and run all the cells.

## Dataset credit

F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. *ACM Transactions on Interactive Intelligent Systems* 5, 4, Article 19. https://doi.org/10.1145/2827872
