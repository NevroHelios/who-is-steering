"""Graph v2 vs hand vs random with the GBM evaluator (same as the deployed stage-1 model)."""
import sys
import graph2
graph2.MODEL_KIND = "gbm"
sys.argv = ["graph2.py"] + sys.argv[1:]
graph2.main()
