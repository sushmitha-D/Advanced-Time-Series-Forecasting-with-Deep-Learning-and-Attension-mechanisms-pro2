
from itertools import product
from config import HIDDEN_DIM, LR

def grid_search():
    return list(product(HIDDEN_DIM, LR))
