import { Component } from '@angular/core';
import { CommonModule } from '@angular/common';
import { OrderListComponent } from './components/order-list/order-list.component';
import { OrderFormComponent } from './components/order-form/order-form.component';

@Component({
  selector: 'app-root',
  standalone: true,
  imports: [CommonModule, OrderListComponent, OrderFormComponent],
  template: `
    <header>
      <h1>📦 Order Management – Kafka Portfolio</h1>
      <span class="subtitle">Arbeitsagentur für Arbeit – Demo Project</span>
    </header>
    <main>
      <app-order-form (orderCreated)="orderList.loadOrders()"></app-order-form>
      <app-order-list #orderList></app-order-list>
    </main>
  `,
  styles: [`
    header { background: #003366; color: white; padding: 16px 24px; }
    header h1 { margin: 0; font-size: 1.4rem; }
    .subtitle { font-size: 0.85rem; opacity: 0.8; }
    main { padding: 24px; display: flex; gap: 32px; flex-wrap: wrap; }
  `]
})
export class AppComponent {}
