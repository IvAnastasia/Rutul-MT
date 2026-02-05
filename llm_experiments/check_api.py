import anthropic
client = anthropic.Anthropic(api_key="")

models = client.models.list()
for m in models.data:
    print(m.id)