import ollama 
# ollama allows you to run models locally without access to a server or the cloud

knowledge_base = []
# loading knowledge source

# vector db representation
# will be a pair of (chunk, embedding)
# embedding is a vector of floats
VECTOR_DB = []

# embedding models
EMBEDDING_MODEL = 'hf.co/CompendiumLabs/bge-base-en-v1.5-gguf'
LANGUAGE_MODEL = 'hf.co/bartowski/Llama-3.2-1B-Instruct-GGUF'

def add_chunk_to_db(chunk):
    # creating and embedding from the ollama embedding model
    embedding = ollama.embed(model=EMBEDDING_MODEL, input=chunk)['embeddings'][0]
    VECTOR_DB.append((chunk, embedding))

def cosine_similarity(embedding_a, embedding_b):
    # function for calculating cosine similarity for two vectors 

    # zip creates pairs using two lists. zig zag
    dot_product = sum([x * y for x, y in zip(embedding_a, embedding_b)])
    norm_a = sum([x**2 for x in embedding_a]) ** 0.5
    norm_b = sum([x**2 for x in embedding_b]) ** 0.5
    return dot_product / (norm_a / norm_b)

def retrieve(query, top_n=3):
    query_embedding_vector = ollama.embed(model=EMBEDDING_MODEL, input=query)['embeddings'][0]

    # calculate similarities between document vectors and query
    similarities = []
    for chunk, embedding in VECTOR_DB:
        similarity = cosine_similarity(query_embedding_vector, embedding)
        similarities.append((chunk, similarity))
    similarities.sort(key=lambda x: x[1], reverse=True)
    return similarities[:top_n]

# load in knowledge base
with open('cat-facts.txt', 'r') as file:
    knowledge_base = file.readlines()
    print(f'loaded {len(knowledge_base)} entries')

# chunk everything in the document
for i, chunk in enumerate(knowledge_base):
    # each line is a chunk
    add_chunk_to_db(chunk) 
    print (f'added chunk {i+1}/{len(knowledge_base)} to vector db')


while (1):
    input_query = input('ask me about cats: ')

    # calculate similarity scores and bring top k results
    retrieved_knowledge = retrieve(input_query)
    if input_query == "quit":
        break;
    print("**retrieved knowledge")
    i = 1
    
    for chunk, similarity in retrieved_knowledge:
        print(f'{i} - (similarity: {similarity:.2f}) {chunk}')
        i+=1

    instruction_prompt = '''You are a helpful chatbot.
    Use only the following pieces of context to answer the question. Don't make up any new information:\n'''
    for chunk, similarity in retrieved_knowledge:
        instruction_prompt = instruction_prompt + "\n" + chunk
        # print(chunk)

    print('----instruction prompt----')
    print(instruction_prompt)
    stream = ollama.chat(
    model=LANGUAGE_MODEL,
    messages=[
        {'role': 'system', 'content': instruction_prompt},
        {'role': 'user', 'content': input_query},
    ],
    stream=True,
    )

    print('response:\n')
    for chunk in stream:
        print(chunk['message']['content'], end='', flush=True)
