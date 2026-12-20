from regression_agent import launch

agent = launch('sample_data.csv')

# Next step:
# agent.next()

# Shortcuts:
# agent.of()  # Overfitting fix (Ridge / Lasso)
# agent.uf()  # Underfitting fix (Polynomial Features)
# agent.fe()  # Automated Feature Engineering
