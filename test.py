import torch
from transformers import T5Tokenizer

from model import Model

tokenizer = T5Tokenizer.from_pretrained("google-t5/t5-small", local_files_only=True)
model = Model.from_pretrained("google-t5/t5-small", local_files_only=True, alpha_weight=0.5, k=5)

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

input_seq = 'translate English to German: That is good.'
input_ids = tokenizer(input_seq, return_tensors="pt", padding='max_length', max_length=20, truncation=True, ).input_ids
input_ids.to(device)
print(input_ids)
print(tokenizer.convert_ids_to_tokens(input_ids[0]))


target_output_seq = 'Das ist gut.'
labels = tokenizer(target_output_seq, return_tensors="pt", padding='max_length', max_length=20, truncation=True).input_ids
labels.to(device)
print(labels)
print(tokenizer.convert_ids_to_tokens(labels[0]))

output_put = model(input_ids=input_ids, labels=labels)

print([name for name, _ in model.named_modules()])