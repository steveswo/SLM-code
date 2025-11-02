import openvino_genai
import time
import json
import argparse

def streamer(subword, file):
    print(subword, end='', flush=True)
    return False
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('model_dir')
    args = parser.parse_args()
    device_config = {
        "INFERENCE_NUM_THREADS": 4,   # Limit CPU threads
        "NUM_STREAMS": 1,             # Optional: control parallel streams
    }
    device = 'CPU'  #device
    pipe = openvino_genai.LLMPipeline(args.model_dir, device)
    config = openvino_genai.GenerationConfig()
    config.max_new_tokens = 250
    system_prompt = (
        "System prompt: You are a local edge agent which will be processing Biomarker tranmission status & rate data. please review the below submissions and give short summary paragraph only of the bio markers and what is at risk."
    )
    conversation_history = system_prompt
    pipe.start_chat()
    with open('output.txt', 'a') as f:
        while True:
            try:
                prompt = """Biomarker,Type,Disease / Pathology,Change vs. Healthy,Saliva Type tested
CRP,Acute-phase protein,"Cardiovascular disease, T2D, PCOS, TB",UP,Whole saliva (WS)
Haptoglobin (Hp),Acute-phase protein,"Myocardial infarction, insulin resistance",UP,WS
Fibrinogen,Acute-phase protein,"Tuberculosis, PCOS",UP,WS
IL-6,Cytokine mRNA / protein,"IBD, oral lichen planus, OSCC",UP,WS & cell-free
IL-1$\beta$,Cytokine,Inflammatory bowel disease,UP,WS
IL-8,Chemokine,"OSCC, IBD",UP,WS
TNF-α,Cytokine,Chronic periodontitis,UP,WS
MMP-8,Protease,"Diabetes, CVD risk, HNSCC",UP,WS
MMP-9,Protease,Periodontitis,UP,WS
MIP-1$\alpha$ (CCL3),Chemokine mRNA,Periodontitis,UP,WS"""
                #print(f"Query: {prompt}")
                conversation_history += f"\n{prompt}"
            except EOFError:
                break
            time.sleep(1)
            #print(conversation_history)
            print('----------')
            pipe.generate(conversation_history, config, lambda subword: streamer(subword, f))
            conversation_history = ''
            f.write('\n----------\n')
            exit()
    pipe.finish_chat()
if '__main__' == __name__:
    # start LLM server
    main()
    # Disconnect MQTT connection
    print("Disconnected!")
