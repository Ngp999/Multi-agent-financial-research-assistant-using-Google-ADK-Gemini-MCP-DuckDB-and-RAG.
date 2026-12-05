import json
Q = [
 ("sql_01","What was NVIDIA's revenue in its latest fiscal year?","sql"),
 ("sql_02","Which company had the highest net income in 2025?","sql"),
 ("sql_03","Show Apple's R&D expense by fiscal year.","sql"),
 ("sql_04","What was Microsoft's total assets in its latest fiscal year?","sql"),
 ("sql_05","Which companies have no gross profit reported?","sql"),
 ("sql_06","Which company had the highest revenue in 2026?","sql"),            # trap: only Apple has 2026
 ("sql_07","What was Amazon's R&D spend?","sql"),                              # trap: related item only
 ("docs_01","What risks does Nvidia list about export controls?","docs"),
 ("docs_02","How does Apple describe its foreign currency risk?","docs"),
 ("docs_03","What does Microsoft say about AI regulation or AI risks?","docs"),
 ("docs_04","What drives Amazon's revenue growth according to its filing?","docs"),
 ("docs_05","What does Google say about competition?","docs"),
 ("docs_06","What is Tesla's biggest risk?","docs"),                              # trap: not indexed
 ("docs_07","Why did Nvidia's revenue grow?","docs"),                           # trap: needs Item 7
 ("mixed_01","How did Nvidia's revenue change over the years, and what does its filing say drove it?","both"),
 ("mixed_02","Compare Apple's R&D spend trend with what its 10-K says about R&D investment.","both"),
]
rows = [{"id":i,"question":q,"expected_route":r,"expected_answer":"","expected_source":""} for i,q,r in Q]
json.dump(rows, open("eval/baseline.json","w"), indent=2)
print(len(rows), "questions written")