import os
import sys
import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from General_Functions import General_Functions

torch.set_printoptions(profile="full")

labels = torch.tensor([0, 1, 0, 2, 1]) # n, type tensor

constraint_matrix = General_Functions().make_constraint_matrix(labels, optimizer_version=True)
Must_Link_Matrix = General_Functions().keep_value(constraint_matrix, 1)
Cannot_Link_Matrix = General_Functions().keep_value(constraint_matrix, -1)

print("Labels:", labels)
print("Constraint matrix:")
print(constraint_matrix)
print("Must_Link_Matrix:")
print(Must_Link_Matrix)
print("Cannot_Link_Matrix:")
print(Cannot_Link_Matrix)
