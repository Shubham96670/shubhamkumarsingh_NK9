import pandas as pd
from sacrebleu.metrics import BLEU, CHRF, TER

# Excel file read
df = pd.read_excel("Book.xlsx")

references = [df["Hindi Translation"].astype(str).tolist()]
hypotheses = df["Model"].fillna("").astype(str).tolist()

# Metrics
bleu = BLEU().corpus_score(hypotheses, references)
chrf = CHRF().corpus_score(hypotheses, references)
ter = TER().corpus_score(hypotheses, references)

# Print
print("BLEU :", bleu.score)
print("CHRF :", chrf.score)
print("TER  :", ter.score)

# Save in txt
with open("scores.txt", "w", encoding="utf-8") as f:
    f.write(f"BLEU: {bleu.score}\n")
    f.write(f"CHRF: {chrf.score}\n")
    f.write(f"TER: {ter.score}\n")

print("scores.txt created successfully.")