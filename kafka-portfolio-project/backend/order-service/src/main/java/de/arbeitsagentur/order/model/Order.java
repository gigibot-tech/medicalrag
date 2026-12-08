package de.arbeitsagentur.order.model;

import jakarta.validation.constraints.NotBlank;
import jakarta.validation.constraints.NotNull;
import jakarta.validation.constraints.Positive;
import lombok.AllArgsConstructor;
import lombok.Builder;
import lombok.Data;
import lombok.NoArgsConstructor;

import java.math.BigDecimal;
import java.time.Instant;
import java.util.UUID;

@Data
@Builder
@NoArgsConstructor
@AllArgsConstructor
public class Order {

    private String id;

    @NotBlank(message = "customerId must not be blank")
    private String customerId;

    @NotBlank(message = "productId must not be blank")
    private String productId;

    @NotNull
    @Positive(message = "quantity must be positive")
    private Integer quantity;

    @NotNull
    @Positive(message = "totalPrice must be positive")
    private BigDecimal totalPrice;

    @Builder.Default
    private OrderStatus status = OrderStatus.PENDING;

    @Builder.Default
    private Instant createdAt = Instant.now();

    /** Factory – guarantees a UUID is always set. */
    public static Order create(String customerId, String productId,
                               Integer quantity, BigDecimal totalPrice) {
        return Order.builder()
                .id(UUID.randomUUID().toString())
                .customerId(customerId)
                .productId(productId)
                .quantity(quantity)
                .totalPrice(totalPrice)
                .build();
    }
}
