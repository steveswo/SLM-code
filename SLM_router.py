import openvino_genai
import time
import json
import argparse
import random

def streamer(subword, file):
    print(subword, end='', flush=True)
    return False
def main():
    print("Loading model...")

    parser = argparse.ArgumentParser()
    parser.add_argument('model_dir')
    args = parser.parse_args()
    device_config = {
        "INFERENCE_NUM_THREADS": 4,   # Limit CPU threads
        "NUM_STREAMS": 1,             # Optional: control parallel streams
    }
    device = 'CPU'  #openvino device
    pipe = openvino_genai.LLMPipeline(args.model_dir, device)
    config = openvino_genai.GenerationConfig()
    config.max_new_tokens = 250
    system_prompt = (
        "System prompt: You are Edge device agent which will programmatically decide what network traffic should across. Only respond with following JSON output: {network type: 5G|RAN|4G}. \n\n"
    )
    conversation_history = system_prompt
    pipe.start_chat()
    with open('output.txt', 'a') as f:
        while True:
            print("\nrunning network latency test...")
            fiveg_data = random.randint(0,20)
            fourg_data = random.randint(4,25)
            ran_data = random.randint(1,15)
            network_data = {"5g": fiveg_data, "4g": fourg_data, "ran": ran_data}
            try:
                # print(f"Query: {prompt}")
                conversation_history += f"\nUser input: {network_data}"
            except EOFError:
                break
            time.sleep(1)
            print(conversation_history)
            print('----------')
            pipe.generate(conversation_history, config, lambda subword: streamer(subword, f))
            conversation_history = ''
            f.write('\n----------\n')
    pipe.finish_chat()
if '__main__' == __name__:
    # start LLM server
    main()
    # Disconnect MQTT connection
    print("Disconnected!")
