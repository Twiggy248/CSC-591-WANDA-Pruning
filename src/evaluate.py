import torch
import torch.nn as nn
from transformers import DistilBertForSequenceClassification as DistilBert
from .data import get_loaders

# Evaluates a given model

def evaluate_model_sst2(model, test_data, device):

    # Disable dropout during evaluation
    was_training = model.training
    model.eval()

    with torch.no_grad():
        results = eval_sst2(model, test_data, device)

    model.train(was_training)

    # Return Loss, Accuracy, Number of Samples
    return results

# Function to evaluate classification accuracy and loss on SST-2
def eval_sst2(model, testloader, device=None):

    if device is None:
        device = next(model.parameters()).device

    # Initialize evaluation metrics
    correct = 0
    total = 0
    total_loss = 0.0

    # Initialize confusion matrix 
    # Rows represent actual labels, columns represent predictions
    # Actual \ Predicted    Negative (0)    Positive (1)
    # Negative (0)          TN              FP
    # Positive (1)          FN              TP
    confusion_matrix = torch.zeros((2, 2), dtype=torch.long)

    # Calculate number of batches
    nsamples = len(testloader)

    print(f"nbatches {nsamples}")

    # Initialize loss function
    loss_fct = nn.CrossEntropyLoss(reduction="sum")

    # Loop through each batch
    with torch.no_grad():
        for i, batch in enumerate(testloader):

            if i % 50 == 0:
                print(f"batch {i}")

            # Prepare inputs and move to device
            inputs = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device).reshape(-1)

            # Forward pass through the model
            logits = model(
                input_ids=inputs,
                attention_mask=attention_mask
            ).logits

            # Get predicted class
            predictions = torch.argmax(logits, dim=-1)

            # Calculate number of correct predictions
            correct += (predictions == labels).sum().item()

            # Update total number of samples
            total += labels.numel()

            # Update confusion matrix
            # Move predictions and labels to CPU for accumulation
            for actual, predicted in zip(labels.cpu(), predictions.cpu()):
                confusion_matrix[actual.item(), predicted.item()] += 1

            # Calculate classification loss
            loss = loss_fct(logits.float(), labels)
            total_loss += loss.item()

    # Calculate classification accuracy
    accuracy = correct / total

    # Calculate average cross-entropy loss
    average_loss = total_loss / total

    # Normalize confusion matrix to percentages
    confusion_matrix = confusion_matrix.float()
    confusion_matrix = (
        confusion_matrix /
        confusion_matrix.sum(dim=1, keepdim=True).clamp(min=1)
    )

    # Empty CUDA cache to save memory
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "accuracy": accuracy,
        "loss": average_loss,
        "confusion_matrix": confusion_matrix
    }
