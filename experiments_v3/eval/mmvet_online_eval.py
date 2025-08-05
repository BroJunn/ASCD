from gradio_client import Client, handle_file
import sys

json_file = sys.argv[1]
output_dir = sys.argv[2]

client = Client("whyu/MM-Vet_Evaluator", download_files=output_dir)

result = client.predict(
    file_obj=handle_file(json_file),
    api_name="/grade"
)


print("result saved to:", result)