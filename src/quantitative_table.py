import pandas as pd

df = pd.read_csv("full_results.csv")

# Create summary for each category
summary = []
for cat in df['category'].unique():
    sub = df[df['category'] == cat]
    summary.append({
        'Category': cat.capitalize(),
        'Pure QEM Med. Rel. Error': sub['qem_rel_error'].median(),
        'Hybrid Med. Rel. Error': sub['hybrid_rel_error'].median(),
        'Improvement (%)': (sub['qem_rel_error'].median() - sub['hybrid_rel_error'].median()) / sub['qem_rel_error'].median() * 100,
        'Pure QEM Runtime (s)': sub['qem_time'].mean(),
        'Hybrid Runtime (s)': sub['hybrid_time'].mean()
    })

# Overall row
summary.append({
    'Category': 'Overall',
    'Pure QEM Med. Rel. Error': df['qem_rel_error'].median(),
    'Hybrid Med. Rel. Error': df['hybrid_rel_error'].median(),
    'Improvement (%)': (df['qem_rel_error'].median() - df['hybrid_rel_error'].median()) / df['qem_rel_error'].median() * 100,
    'Pure QEM Runtime (s)': df['qem_time'].mean(),
    'Hybrid Runtime (s)': df['hybrid_time'].mean()
})

out_df = pd.DataFrame(summary)
out_df.to_csv("quantitative_table.csv", index=False)
print("Saved quantitative_table.csv – open in Excel, format with bold headers, and copy to PowerPoint.")