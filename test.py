from transformers import T5Tokenizer, T5ForConditionalGeneration

tokenizer = T5Tokenizer.from_pretrained("google-t5/t5-small", local_files_only=True)
model = T5ForConditionalGeneration.from_pretrained("google-t5/t5-small", local_files_only=True)

input_seq = 'translate English to German: That is good.'
input_seq1 = 'translate English to German: That is '
input_ids = tokenizer([input_seq, input_seq1], return_tensors="pt", padding='max_length', max_length=20, truncation=True, ).input_ids
print(input_ids)
print(tokenizer.convert_ids_to_tokens(input_ids[0]))
print(tokenizer.convert_ids_to_tokens(input_ids[1]))

target_output_seq = 'Das ist gut.'
target_output_seq1 = 'Das ist'

with tokenizer.as_target_tokenizer():
    labels = tokenizer([target_output_seq, target_output_seq1], return_tensors="pt", padding='max_length', max_length=20, truncation=True).input_ids

print(labels)
print(tokenizer.convert_ids_to_tokens(labels[0]))
print(tokenizer.convert_ids_to_tokens(labels[1]))

output_put = model(input_ids=input_ids, labels=labels)
print(output_put.logits.shape)