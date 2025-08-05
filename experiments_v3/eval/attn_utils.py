import torch


def get_sys_len(question_prompt, tokenizer, question_content, tokenizer_image_token):
    def find_exact_subtensor(main_tensor, sub_tensor):
        """
        Find the starting index of an exact sub_tensor within main_tensor.

        Parameters:
        - main_tensor (torch.Tensor): 1D tensor.
        - sub_tensor (torch.Tensor): 1D tensor to find within main_tensor.

        Returns:
        - int: Starting index if found, else -1.
        """
        main_length = len(main_tensor)
        sub_length = len(sub_tensor)

        if sub_length > main_length:
            return -1  # Sub-tensor is longer than main tensor

        for i in range(main_length - sub_length + 1):
            # Slice the main tensor
            segment = main_tensor[i:i + sub_length]
            if torch.equal(segment, sub_tensor):
                return i  # Match found

        return -1  # No match found

    question_prompt_ids = tokenizer_image_token(question_prompt, tokenizer, return_tensors='pt')
    question_content_ids = tokenizer_image_token(question_content, tokenizer, return_tensors='pt')
    ques_start_idx = find_exact_subtensor(question_prompt_ids, question_content_ids)

    return ques_start_idx
