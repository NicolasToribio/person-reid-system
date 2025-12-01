"""
FS_train_market1501.py
Train OSNet model on Market-1501 dataset
"""

import torch
import torchreid
import sys
from pathlib import Path

def train_model():
    print("="*60)
    print("TRAINING OSNET ON MARKET-1501")
    print("="*60)
    
    # Check GPU
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\nDevice: {device}")
    if device == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    # Setup data manager
    print("\nLoading Market-1501 dataset...")
    datamanager = torchreid.data.ImageDataManager(
        root='data',
        sources='market1501',
        targets='market1501',
        height=256,
        width=128,
        batch_size_train=64,  # Reduce to 32 if VRAM issues
        batch_size_test=100,
        transforms=['random_flip', 'random_crop', 'random_erase'],
        num_instances=4,
        train_sampler='RandomIdentitySampler'
    )
    
    print(f"✓ Dataset loaded")
    print(f"  Training identities: {datamanager.num_train_pids}")
    print(f"  Training images: {len(datamanager.train_loader.dataset)}")
    print(f"  Test images: {len(datamanager.test_loader['market1501']['query'])}")
    
    # Build model
    print("\nBuilding OSNet model...")
    model = torchreid.models.build_model(
        name='osnet_x1_0',
        num_classes=datamanager.num_train_pids,
        loss='softmax',
        pretrained=True
    )
    
    model = model.cuda() if device == 'cuda' else model
    print(f"✓ Model built with {datamanager.num_train_pids} classes")
    
    # Optimizer
    optimizer = torchreid.optim.build_optimizer(
        model,
        optim='adam',
        lr=0.0003
    )
    
    # Learning rate scheduler
    scheduler = torchreid.optim.build_lr_scheduler(
        optimizer,
        lr_scheduler='single_step',
        stepsize=20
    )
    
    # Build engine
    engine = torchreid.engine.ImageSoftmaxEngine(
        datamanager,
        model,
        optimizer=optimizer,
        scheduler=scheduler,
        label_smooth=True
    )
    
    # Training configuration
    max_epoch = 60
    eval_freq = 10  # Evaluate every 10 epochs
    save_dir = 'models/reid/trained'
    
    print(f"\nTraining configuration:")
    print(f"  Max epochs: {max_epoch}")
    print(f"  Batch size: 64")
    print(f"  Learning rate: 0.0003")
    print(f"  Eval frequency: every {eval_freq} epochs")
    print(f"  Save directory: {save_dir}")
    
    print("\n" + "="*60)
    print("STARTING TRAINING")
    print("="*60)
    print("This will take 2-4 hours on GPU...")
    print("="*60 + "\n")
    
    # Create save directory
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    
    # Train
    engine.run(
        save_dir=save_dir,
        max_epoch=max_epoch,
        eval_freq=eval_freq,
        print_freq=20,
        test_only=False
    )
    
    print("\n" + "="*60)
    print("TRAINING COMPLETE!")
    print("="*60)
    
    # Final evaluation
    print("\nRunning final evaluation...")
    engine.test(
        dist_metric='cosine',
        normalize_feature=True,
        visrank=False,
        ranks=[1, 5, 10, 20]
    )
    
    print(f"\n✓ Model saved to: {save_dir}/model.pth.tar-{max_epoch}")
    print("\nNext steps:")
    print("1. Download trained model to local machine")
    print("2. Update FS_reid_pipeline.py to use trained weights")
    print("3. Run FS_test_pipeline.py to see improved results")


def evaluate_model(model_path):
    """Evaluate a trained model"""
    print(f"Evaluating model: {model_path}")
    
    # Load data
    datamanager = torchreid.data.ImageDataManager(
        root='data/market1501',
        sources='market1501',
        targets='market1501',
        height=256,
        width=128,
        batch_size_test=100
    )
    
    # Load model
    model = torchreid.models.build_model(
        name='osnet_x1_0',
        num_classes=datamanager.num_train_pids,
        loss='softmax',
        pretrained=False
    )
    
    checkpoint = torch.load(model_path)
    model.load_state_dict(checkpoint['state_dict'])
    model = model.cuda() if torch.cuda.is_available() else model
    
    # Build engine
    optimizer = torchreid.optim.build_optimizer(model, optim='adam', lr=0.0003)
    scheduler = torchreid.optim.build_lr_scheduler(optimizer, lr_scheduler='single_step')
    
    engine = torchreid.engine.ImageSoftmaxEngine(
        datamanager,
        model,
        optimizer=optimizer,
        scheduler=scheduler
    )
    
    # Evaluate
    engine.test(
        dist_metric='cosine',
        normalize_feature=True,
        visrank=False,
        ranks=[1, 5, 10, 20]
    )


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--eval', type=str, default=None, 
                       help='Path to model checkpoint for evaluation only')
    args = parser.parse_args()
    
    if args.eval:
        evaluate_model(args.eval)
    else:
        train_model()