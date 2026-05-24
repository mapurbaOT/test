import os
from pipeline import app

def main():
    chunk = """
    # Install NGINX Custom Build
    To install our custom web server, extract the archive, build the source code using make, and start the service.

    1. Download standard nginx package source.
    2. Run standard configure.
    3. Run make and make install.
    4. Start the server.
    """

    os_target = "almalinux:8"

    initial_state = {
        "chunk": chunk,
        "os_target": os_target
    }

    # Mock LLM for testing
    import pipeline
    class MockLLM:
        def __init__(self, *args, **kwargs):
            self.call_count = 0

        def invoke(self, messages):
            self.call_count += 1
            class Response:
                def __init__(self, content):
                    self.content = content

            sys_msg = messages[0].content
            print(f"[MockLLM call {self.call_count}] Handling request for: {sys_msg[:50]}...")
            if "System Architect" in sys_msg:
                return Response("Requires yum install -y gcc pcre-devel zlib-devel make wget tar")
            elif "DevOps Automation Engineer" in sys_msg:
                if self.call_count == 2:
                    return Response("```bash\n#!/bin/bash\nset -euo pipefail\nmissingcmd\n```")
                else:
                    # Let's just always return something that works after the first failure
                    return Response("```bash\n#!/bin/bash\nset -euo pipefail\necho 'Mocking successful build'\n```")
            elif "Senior Dev" in sys_msg:
                return Response("The script failed because missingcmd was not found.")
            elif "Publisher" in sys_msg:
                return Response("Here is the final script...")

            return Response("")

    pipeline.llm = MockLLM()

    print("Running pipeline...")
    result = pipeline.app.invoke(initial_state)

    print("\n--- Final Markdown Output ---")
    print(result.get("final_output", "No final output generated."))

if __name__ == "__main__":
    main()
