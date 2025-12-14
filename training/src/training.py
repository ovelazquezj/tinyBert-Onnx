"""
Módulo de entrenamiento para TinyBERT Spanish Intent Classification
"""

import os
import torch
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup
from tqdm.auto import tqdm
from datetime import datetime


class IntentClassifierTrainer:
    """Entrenador para clasificación de intenciones."""
    
    def __init__(self, model, train_loader, val_loader, device, 
                 learning_rate=3e-5, epochs=8, warmup_steps=0,
                 checkpoint_dir="./checkpoints", early_stopping_patience=3):
        """
        Args:
            model: Modelo transformers
            train_loader, val_loader: DataLoaders
            device: torch.device
            learning_rate: LR
            epochs: Número de épocas
            warmup_steps: Pasos de warmup
            checkpoint_dir: Directorio para guardar checkpoints
            early_stopping_patience: Paciencia para early stopping
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.epochs = epochs
        self.checkpoint_dir = checkpoint_dir
        self.early_stopping_patience = early_stopping_patience
        
        # Optimizador
        self.optimizer = AdamW(self.model.parameters(), lr=learning_rate)
        
        # Scheduler
        num_training_steps = epochs * len(train_loader)
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=num_training_steps
        )
        
        # Scaler para mixed precision (si hay GPU)
        self.scaler = torch.cuda.amp.GradScaler(
            enabled=torch.cuda.is_available()
        )
        
        # Tracking
        self.best_val_loss = float('inf')
        self.best_epoch = 0
        self.patience_counter = 0
        self.history = {'train_loss': [], 'val_loss': []}
        
        # Crear directorio
        os.makedirs(checkpoint_dir, exist_ok=True)
    
    def train_epoch(self, epoch):
        """Entrena una época."""
        self.model.train()
        total_loss = 0.0
        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch+1}/{self.epochs}")
        
        for batch in pbar:
            # Mover batch al dispositivo
            for key in batch:
                batch[key] = batch[key].to(self.device, non_blocking=True)
            
            self.optimizer.zero_grad(set_to_none=True)
            
            # Forward pass con mixed precision
            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                outputs = self.model(**batch)
                loss = outputs.loss
            
            # Backward pass
            self.scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.scheduler.step()
            
            total_loss += loss.item()
            pbar.set_postfix({'loss': loss.item()})
        
        avg_loss = total_loss / len(self.train_loader)
        self.history['train_loss'].append(avg_loss)
        
        return avg_loss
    
    def validate(self):
        """Valida el modelo."""
        self.model.eval()
        total_loss = 0.0
        
        with torch.no_grad():
            pbar = tqdm(self.val_loader, desc="Validation")
            for batch in pbar:
                for key in batch:
                    batch[key] = batch[key].to(self.device, non_blocking=True)
                
                with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                    outputs = self.model(**batch)
                    loss = outputs.loss
                
                total_loss += loss.item()
                pbar.set_postfix({'loss': loss.item()})
        
        avg_loss = total_loss / len(self.val_loader)
        self.history['val_loss'].append(avg_loss)
        
        return avg_loss
    
    def save_checkpoint(self, epoch, val_loss, is_best=False):
        """Guarda checkpoint del modelo."""
        checkpoint_path = os.path.join(
            self.checkpoint_dir,
            f"checkpoint_epoch_{epoch+1}.pt"
        )
        
        torch.save(self.model.state_dict(), checkpoint_path)
        
        if is_best:
            best_path = os.path.join(self.checkpoint_dir, "best_model.pt")
            torch.save(self.model.state_dict(), best_path)
            print(f"✓ Nuevo mejor modelo guardado: {best_path}")
        
        return checkpoint_path
    
    def train(self, save_interval=1):
        """
        Entrena el modelo por el número de épocas configurado.
        
        Args:
            save_interval: Guardar checkpoint cada N épocas
        
        Returns:
            best_epoch, best_val_loss
        """
        print(f"\n{'='*70}")
        print(f"Iniciando entrenamiento: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Device: {self.device}")
        print(f"Épocas: {self.epochs}")
        print(f"{'='*70}\n")
        
        for epoch in range(self.epochs):
            # Entrenamiento
            train_loss = self.train_epoch(epoch)
            print(f"Epoch {epoch+1} - Train Loss: {train_loss:.4f}")
            
            # Validación
            val_loss = self.validate()
            print(f"Epoch {epoch+1} - Val Loss: {val_loss:.4f}")
            
            # Early stopping
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.best_epoch = epoch
                self.patience_counter = 0
                is_best = True
            else:
                self.patience_counter += 1
                is_best = False
            
            # Guardar checkpoint
            if (epoch + 1) % save_interval == 0 or is_best:
                self.save_checkpoint(epoch, val_loss, is_best)
            
            # Early stopping check
            if self.patience_counter >= self.early_stopping_patience:
                print(f"\n⚠ Early stopping en epoch {epoch+1}")
                break
            
            print()
        
        print(f"{'='*70}")
        print(f"Entrenamiento completado")
        print(f"Mejor epoch: {self.best_epoch + 1}")
        print(f"Mejor val_loss: {self.best_val_loss:.4f}")
        print(f"{'='*70}\n")
        
        return self.best_epoch, self.best_val_loss
    
    def load_best_checkpoint(self):
        """Carga el mejor checkpoint."""
        best_path = os.path.join(self.checkpoint_dir, "best_model.pt")
        if os.path.exists(best_path):
            self.model.load_state_dict(torch.load(best_path, map_location=self.device))
            print(f"✓ Mejor modelo cargado: {best_path}")
        else:
            print(f"⚠ No se encontró checkpoint: {best_path}")
    
    def get_history(self):
        """Retorna histórico de entrenamiento."""
        return self.history
