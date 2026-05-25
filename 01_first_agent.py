import os
import getpass
import argparse

from langchain_deepseek import ChatDeepSeek
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate

from concurrent.futures import ThreadPoolExecutor, TimeoutError

def parse_args():
    parser = argparse.ArgumentParser(
        description="A simple agent that uses LangChain to interact with DeepSeek's Chat API."
    )
    parser.add_argument(
        "--provider",
        type=str,
        default="deepseek",
        help="The provider to use for the LLM (default: deepseek)."
    )
    parser.add_argument(
        "--api_key",
        type=str,
        default=os.getenv("DEEPSEEK_API_KEY"),
        help="Your API key (default: from DEEPSEEK_API_KEY environment variable)."
    )
    parser.add_argument(
        "--model",
        type=str,
        default="deepseek-v4-flash",
        help="The name of the DeepSeek model to use (default: deepseek-v4-flash)."
    )
    return parser.parse_args()

def run_with_timeout(func, timeout_seconds, *args, **kwargs):
    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(func, *args, **kwargs)
        return future.result(timeout=timeout_seconds)

if __name__ == '__main__':
    args = parse_args()
    if not args.api_key:
        print(
            "[Error]: API key is required. "
            "Please set it via the --api_key argument "
            "or the ***_API_KEY environment variable."
        )
        args.api_key = getpass.getpass(
            "Input your API key(no response):"
        ).strip()

    if args.provider == "deepseek":
        llm = ChatDeepSeek(
            model=args.model,
            api_key=args.api_key,
        )
    elif args.provider == "openai":
        llm = ChatOpenAI(
            model=args.model,
            api_key=args.api_key,
            verbose=True,
            timeout=20,
        )
    else:
        raise ValueError(f"Unsupported provider: {args.provider}")

    prompt = ChatPromptTemplate.from_template(
        "Please explain: {topic}"
    )
    chain = prompt | llm

    print("LLM initialized with model:", args.model)
    print("API_KEY config: ", args.api_key[:8] + "..." + args.api_key[-4:])
    try:
        response = run_with_timeout(
            chain.invoke, 20, {"topic": "What is LangChain?"}
        )
    except TimeoutError:
        print("[Error]: The request timed out after 20 seconds.")
    except Exception as e:
        print("[Error]:", e)
    else:
        print("Response:", response.content)
