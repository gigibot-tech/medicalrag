import { Component, EventEmitter, Output } from '@angular/core';
import { CommonModule } from '@angular/common';
import { ReactiveFormsModule, FormBuilder, FormGroup, Validators } from '@angular/forms';
import { OrderService } from '../../services/order.service';
import { CreateOrderRequest } from '../../models/order.model';

@Component({
  selector: 'app-order-form',
  standalone: true,
  imports: [CommonModule, ReactiveFormsModule],
  template: `
    <div class="form-card">
      <h3>New Order</h3>
      <form [formGroup]="form" (ngSubmit)="submit()">
        <div class="field">
          <label>Customer ID</label>
          <input formControlName="customerId" placeholder="C-001" />
        </div>
        <div class="field">
          <label>Product ID</label>
          <input formControlName="productId" placeholder="P-001" />
        </div>
        <div class="field">
          <label>Quantity</label>
          <input formControlName="quantity" type="number" min="1" />
        </div>
        <div class="field">
          <label>Total Price (€)</label>
          <input formControlName="totalPrice" type="number" step="0.01" min="0.01" />
        </div>
        <button type="submit" [disabled]="form.invalid || loading">
          {{ loading ? 'Submitting…' : 'Create Order' }}
        </button>
        <p *ngIf="errorMessage" class="error">{{ errorMessage }}</p>
      </form>
    </div>
  `,
  styles: [`
    .form-card { border: 1px solid #ddd; padding: 16px; border-radius: 8px; max-width: 400px; }
    .field { margin-bottom: 12px; display: flex; flex-direction: column; gap: 4px; }
    label { font-weight: 600; font-size: 0.9em; }
    input { padding: 6px 10px; border: 1px solid #ccc; border-radius: 4px; }
    button { padding: 8px 20px; background: #007bff; color: white; border: none; border-radius: 4px; cursor: pointer; }
    button:disabled { opacity: 0.6; cursor: not-allowed; }
    .error { color: #dc3545; margin-top: 8px; }
  `]
})
export class OrderFormComponent {
  @Output() orderCreated = new EventEmitter<void>();

  form: FormGroup;
  loading = false;
  errorMessage = '';

  constructor(private fb: FormBuilder, private orderService: OrderService) {
    this.form = this.fb.group({
      customerId: ['', [Validators.required, Validators.minLength(1)]],
      productId:  ['', [Validators.required, Validators.minLength(1)]],
      quantity:   [1,  [Validators.required, Validators.min(1)]],
      totalPrice: [0,  [Validators.required, Validators.min(0.01)]]
    });
  }

  submit(): void {
    if (this.form.invalid) return;
    this.loading = true;
    this.errorMessage = '';
    const req: CreateOrderRequest = this.form.value;
    this.orderService.createOrder(req).subscribe({
      next: () => {
        this.loading = false;
        this.form.reset({ quantity: 1, totalPrice: 0 });
        this.orderCreated.emit();
      },
      error: (err) => {
        this.loading = false;
        this.errorMessage = err?.error?.details ?? 'An error occurred';
      }
    });
  }
}
