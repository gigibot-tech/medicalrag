import { Component, OnInit } from '@angular/core';
import { CommonModule } from '@angular/common';
import { Order, OrderStatus } from '../../models/order.model';
import { OrderService } from '../../services/order.service';

@Component({
  selector: 'app-order-list',
  standalone: true,
  imports: [CommonModule],
  template: `
    <div class="container">
      <h2>Orders</h2>
      <table *ngIf="orders.length; else empty">
        <thead>
          <tr>
            <th>ID</th>
            <th>Customer</th>
            <th>Product</th>
            <th>Qty</th>
            <th>Total (€)</th>
            <th>Status</th>
            <th>Actions</th>
          </tr>
        </thead>
        <tbody>
          <tr *ngFor="let order of orders">
            <td>{{ order.id | slice:0:8 }}…</td>
            <td>{{ order.customerId }}</td>
            <td>{{ order.productId }}</td>
            <td>{{ order.quantity }}</td>
            <td>{{ order.totalPrice | number:'1.2-2' }}</td>
            <td><span [class]="'badge badge-' + order.status.toLowerCase()">{{ order.status }}</span></td>
            <td>
              <button (click)="confirmOrder(order)" [disabled]="order.status !== 'PENDING'">Confirm</button>
              <button (click)="deleteOrder(order.id)" class="danger">Delete</button>
            </td>
          </tr>
        </tbody>
      </table>
      <ng-template #empty><p>No orders found.</p></ng-template>
    </div>
  `,
  styles: [`
    table { width: 100%; border-collapse: collapse; }
    th, td { padding: 8px 12px; border: 1px solid #ddd; text-align: left; }
    th { background: #f5f5f5; }
    .badge { padding: 2px 8px; border-radius: 4px; font-size: 0.8em; }
    .badge-pending { background: #fff3cd; color: #856404; }
    .badge-confirmed { background: #d1ecf1; color: #0c5460; }
    .badge-shipped { background: #cce5ff; color: #004085; }
    .badge-delivered { background: #d4edda; color: #155724; }
    .badge-cancelled { background: #f8d7da; color: #721c24; }
    button { margin-right: 4px; cursor: pointer; }
    .danger { background: #dc3545; color: white; border: none; padding: 4px 8px; border-radius: 4px; }
  `]
})
export class OrderListComponent implements OnInit {
  orders: Order[] = [];

  constructor(private orderService: OrderService) {}

  ngOnInit(): void {
    this.loadOrders();
  }

  loadOrders(): void {
    this.orderService.getOrders().subscribe(orders => (this.orders = orders));
  }

  confirmOrder(order: Order): void {
    this.orderService.updateStatus(order.id, 'CONFIRMED').subscribe(() => this.loadOrders());
  }

  deleteOrder(id: string): void {
    this.orderService.deleteOrder(id).subscribe(() => this.loadOrders());
  }
}
