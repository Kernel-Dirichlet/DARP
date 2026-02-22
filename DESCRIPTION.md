DESCRIPTION 


We are making a differentiable and adaptive RAG 
pipeline. This must leverage

1) differentiable indexer 
2) differentiable retriever
3) an active learning step to query user for evaluation 
4) a reward model which learns to predict user's evaluation 


**MUST HAVES**

DON'T PUT ALL LOGIC IN ONE FILE, DO NOT BE AFRAID TO PUT MODELS IN ONE FILE
UTILITY FUNCTIONS IN ANOTHER FILE, TRAINER IN ANOTHER FILE, ETC. 

DON'T FORGET TO ALSO HAVE AN "INFERENCE" WHERE THE USER CAN INTERACT
WITH THE MODEL VIA A CHAT INTERFACE LIKE REGULAR RAG SYSTEMS. THIS SHOULD
WORK JUST LIKE A RAG SYSTEM AT INFERENCE TIME 


We are going to use the pytorch, pytorch-metric-learning, ollama, and transformers library to achieve our goals. 

ALGORITHM: 

Start with a corpus of documents C. 

STAGE 1: INDEXING 

The indexer model will be a Multi-Headed Attention block 
followed by several other modules. 

INPUT: documents (batched from Corpus)
Output: 
    1) WINDOW: a start index i and end index j representing which sections
               of the document to chunk. 

        EXAMPLE: if the document is "The cat is on the roof", the indexer might output (0, 3) to represent the chunk "The cat is".

        The way the window dimension is constructed is take the document chunk size and make the
        output dimension equal to the document chunk size. 
        Then we can apply a softmax to get a probability distribution over the possible start and end indices.
    
        the window will be modeled by a shallow MLP

        2) EMBEDDING: a dense vector representation of the document chunk,
                    taken from the window defined by the start and end indices.
        
          The embedding takes output from the window model and then
          computes the embedding representation of the document chunk.
        
        3) TAG: There will be a tag model $T_{\theta}$ which will input 
                the document chunk, window and propose a tag for the document chunk.
           
        The tag will be a categorical variable representing the type of information in the document chunk.
        Note that duplicate tags are not allowed, so we will keep a running list of tags 
        a model will determine whether to reuse a tag or create a new one.

        The output of the tag model will be a probability distrubution over
        existing tags and "new_tag" where we will use an ollama model to generate a new tag if "new_tag" is selected.


STAGE 2: RETRIEVAL

The retriever model will use the indexer outputs to retrieve relevant chunks. 
Let's discuss data format first. 

After indexing, we have a set of indexed document chunks, each with:
1) the document chunk text
2) the embedding vector
3) the assigned tag 

The retriever will take a query and retrieve relevant chunks.
During training, we use an ollama model to generate plausible queries
based on the indexed document chunks.

The retriever will be composed of two differentiable model 

retriver_tag model = maps query to a tag distribution
retriever_embedding model = maps query to an embedding vector 

note the embedding model will only fetch documents under the tag(s) predicted by the tag model

example: if the query is "what is the capital of France", the tag(s) could be
         1) "geography"
         2) "capital cities"

         so we will search over the document chunks tagged with "geography" and "capital cities" and then use the embedding model to find the most relevant chunks among those.

STAGE 3: ACTIVE LEARNING 

In this stage, we will have a user in the loop to provide feedback on the retrieved chunks.

We will have a user interface where the user can see the retrieved chunks and provide feedback on their relevance to the query.

the user provides a relevance score for each retrieved chunk, which will be used to update the reward model.

The reward model also learns via supervision to predict a user's relevance score based on the retrieved chunks and the query.

THE MODEL MUST BE END-TO-END DIFFERENTIABLE, meaning that the gradients from the reward model can flow back through the retriever and indexer to update their parameters based on the user's feedback.

Additionally, the reward model only queries the user "user_query" times per training iteration to ensure that we are not overwhelming the user with too many queries.

NOTE: ACTIVE LEARNING HAS 

data points where label (i.e. relevance score) is known 
data points where label is unknown (no relevance assigned yet)
data points where label is queried from user (actively selected for labeling)

WHEN TRAINING, I want DETAILED LOGGING WHICH HAS 

all the model outputs (line by line) along with the loss values. 
I also want to track the progress of the reward model's predictions over time, to see how it improves with user feedback.

we also will write the logs to a file. 
STAGE 4: REWARD MODEL
The reward model will be a neural network that takes as input the retrieved chunks and the query, and outputs a predicted relevance score.

ADD COMMENTS TO CODE USING THIS DOCUMENT TO EXPLAIN WHAT STAGE WE ARE IN 
AND HOW IT FITS INTO THE LARGER PICTURE

**MAKE SURE TO USE UTILITY FUNCTIONS TO CREATE THE CORPUS, DO NECESSARY
TENSOR CONVERSIONS, USER INTERFACE FOR ACTIVE LEARNING, AND DO NOT 
HARDCODE VALUES - MAKE IT AS MODULAR AS POSSIBLE. I ALSO SHOULD BE ABLE TO INTERACT
WITH THE TRAINER USING ARGPARSE/THE COMMAND LINE WITH DIFFERENT HYPERPARAMETERS.**
USING LONG FLAGS LIKE --lr, --batch_size, --num_epochs, etc. 





