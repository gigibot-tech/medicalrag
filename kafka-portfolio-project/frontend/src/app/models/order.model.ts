export interface Order {
  id: string;
  customerId: string;
  productId: string;
  quantity: number;
  totalPrice: number;
  status: OrderStatus;
  createdAt: string;
}

export type OrderStatus =
  | 'PENDING'
  | 'CONFIRMED'
  | 'SHIPPED'
  | 'DELIVERED'
  | 'CANCELLED';

export interface CreateOrderRequest {
  customerId: string;
  productId: string;
  quantity: number;
  totalPrice: number;
}
