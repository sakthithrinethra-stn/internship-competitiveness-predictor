import pandas as pd
import random

def generate_label(cgpa, dsa, projects, internships, aptitude):

    score = (
        cgpa * 8 +
        dsa * 0.5 +
        projects * 6 +
        internships * 10 +
        aptitude * 0.3
    )

    if score >= 80:
        return "Highly Competitive"
    elif score >= 60:
        return "Competitive"
    else:
        return "Needs Improvement"


data = []

for _ in range(100):

    cgpa = round(random.uniform(6.0, 9.8), 1)
    dsa = random.randint(30, 100)
    projects = random.randint(0, 6)
    internships = random.randint(0, 3)
    aptitude = random.randint(40, 100)

    label = generate_label(cgpa, dsa, projects, internships, aptitude)

    data.append([cgpa, projects, dsa, internships, aptitude, label])


df = pd.DataFrame(data, columns=[
    "cgpa",
    "projects_completed",
    "dsa_score",
    "internships_completed",
    "aptitude_score",
    "category"
])

print(df["category"].value_counts())

df.to_csv("data/internship_data.csv", index=False)

print("Dataset regenerated successfully!")