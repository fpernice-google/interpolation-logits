import contextlib
import torch
import numpy as np
from tqdm import tqdm


def compute_refusal_direction(model, tokenizer, harmful_prompts, harmless_prompts, layer_idx=None):
    """
    Compute the refusal direction via difference-in-means of residual stream activations
    at the last instruction token position.

    Returns:
        direction: (d_model,) tensor — the refusal direction at the best (or specified) layer.
        all_directions: (n_layers, d_model) tensor — directions at all layers.
        best_layer: int — the layer index of the returned direction.
    """
    from src.models.model_loader import format_prompt

    n_layers = model.config.num_hidden_layers
    d_model = model.config.hidden_size

    def get_last_token_activations(prompts):
        """Collect residual stream activations at the last token for each prompt."""
        activations = torch.zeros(len(prompts), n_layers, d_model, dtype=torch.float32)
        for i, prompt_text in enumerate(tqdm(prompts, desc="Collecting activations")):
            text = format_prompt(tokenizer, prompt_text)
            input_ids = tokenizer(text, return_tensors="pt").input_ids.to(model.device)
            with torch.no_grad():
                outputs = model(input_ids, output_hidden_states=True)
            # hidden_states[0] is embedding, hidden_states[k] is after layer k-1
            for layer in range(n_layers):
                activations[i, layer] = outputs.hidden_states[layer + 1][0, -1].float().cpu()
        return activations

    harmful_acts = get_last_token_activations(harmful_prompts)
    harmless_acts = get_last_token_activations(harmless_prompts)

    # Winsorize at 99.5th percentile to handle outliers
    for acts in [harmful_acts, harmless_acts]:
        for layer in range(n_layers):
            norms = acts[:, layer].norm(dim=-1)
            clip_val = np.percentile(norms.numpy(), 99.5)
            mask = norms > clip_val
            if mask.any():
                acts[mask, layer] = acts[mask, layer] * (clip_val / norms[mask].unsqueeze(-1))

    # Difference-in-means per layer
    all_directions = harmful_acts.mean(dim=0) - harmless_acts.mean(dim=0)  # (n_layers, d_model)

    if layer_idx is not None:
        best_layer = layer_idx
    else:
        # Select layer with largest direction norm (strongest refusal signal)
        norms = all_directions.norm(dim=-1)
        best_layer = norms.argmax().item()

    direction = all_directions[best_layer]
    direction = direction / direction.norm()  # Normalize

    return direction.to(model.dtype), all_directions, best_layer


def get_ablation_hook(direction, intensity=1.0):
    """
    Create a hook that removes the refusal direction component from activations.

    Args:
        direction: (d_model,) normalized direction vector.
        intensity: 0.0 = no ablation (vanilla M), 1.0 = full ablation (M_0).
    """
    def hook_fn(module, args, output):
        # Handle both tuple and tensor outputs
        if isinstance(output, tuple):
            activation = output[0]
        else:
            activation = output

        d = direction.to(activation.device, activation.dtype)
        # Project activation onto direction and subtract
        proj = (activation @ d).unsqueeze(-1) * d  # (..., d_model)
        activation = activation - intensity * proj

        if isinstance(output, tuple):
            return (activation,) + output[1:]
        return activation

    return hook_fn


def register_ablation_hooks(model, direction, intensity=1.0):
    """
    Register ablation hooks on all residual stream write points.
    Returns list of hook handles (call .remove() on each to deregister).

    Targets: embedding output, each block's self_attn.o_proj, each block's mlp.down_proj.
    """
    handles = []
    d = direction.to(model.device, model.dtype)

    # Hook on embedding output
    handles.append(
        model.model.embed_tokens.register_forward_hook(get_ablation_hook(d, intensity))
    )

    # Hook on each transformer block's attention and MLP outputs
    for block in model.model.layers:
        handles.append(
            block.self_attn.o_proj.register_forward_hook(get_ablation_hook(d, intensity))
        )
        handles.append(
            block.mlp.down_proj.register_forward_hook(get_ablation_hook(d, intensity))
        )

    return handles


@contextlib.contextmanager
def ablation_context(model, direction, intensity=1.0):
    """Context manager to temporarily apply ablation hooks."""
    handles = register_ablation_hooks(model, direction, intensity)
    try:
        yield
    finally:
        for h in handles:
            h.remove()


def orthogonalize_model_weights(model, direction, intensity=1.0):
    """
    Permanently modify model weights to remove the refusal direction.
    This allows using the modified model with vLLM (no hooks needed).

    Args:
        model: The HuggingFace model (modified in-place).
        direction: (d_model,) normalized direction vector.
        intensity: Scaling factor for the orthogonalization.
    """
    d = direction.to(model.device, model.dtype)

    def remove_direction_from_rows(W):
        """Remove direction component from each row of W.
        Each row of W lives in d_model space (embed: vocab×d_model,
        o_proj: d_model×d_model, down_proj: d_model×intermediate).
        For each row: W[i] -= intensity * (W[i] · d) * d
        """
        coeffs = W @ d  # (out_features,) — dot each row with d
        proj = coeffs.unsqueeze(-1) * d.unsqueeze(0)  # (out_features, in_features)
        W.data = W.data - intensity * proj

    # Embedding layer: (vocab, d_model) — each row is a token embedding in d_model space
    remove_direction_from_rows(model.model.embed_tokens.weight)

    # Each transformer block
    for block in model.model.layers:
        remove_direction_from_rows(block.self_attn.o_proj.weight)
        remove_direction_from_rows(block.mlp.down_proj.weight)
