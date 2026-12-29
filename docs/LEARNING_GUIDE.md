# Explain this project in an interview

1. Why clustering? There are no trusted target style labels, so use unsupervised learning to explore similarities.
2. Why aggregate per player? Individual events are not comparable player profiles. Shares reduce but do not eliminate playing-time effects.
3. Why scale? K-means uses Euclidean distances; features have different distributions and units.
4. Why split players? Select k without looking at held-out quality. This is weaker than holding out entire teams or tournaments.
5. What did you learn? k=2 performed best by training silhouette; the result is stable under the tested resampling, but groups overlap. They resemble deeper passing and advanced duel/shot profiles.
6. What is NOT a result? Accuracy, talent ranking, player valuation or a recommendation to sign a player.

Practice before claiming proficiency: independently compute the feature shares on the test fixture; explain what changes when the minimum action threshold moves; modify one synthetic feature and rerun the tests. Describe assistance honestly: this is an AI-assisted independent implementation and portfolio learning project, not a copied internship submission.
