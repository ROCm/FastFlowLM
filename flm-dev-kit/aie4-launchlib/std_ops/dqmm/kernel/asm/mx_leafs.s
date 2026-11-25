	.text
	.section	.text.mx_leafs,"ax",@progbits
	.globl	mx_leafs
	.p2align	5
	.type	mx_leafs,@function
mx_leafs:
	mov	p3, p0
	nop
	mov	p0, p2
	nop
	mov	p2, p3
	nop
	mov	r26, r8
	mov	r27, r9
	mov	r20, r0
	mov	r21, r2
	movx	r8, #776
	movx	r9, #776
	movx	r24, #0
	movx	r25, #0
	movxm	m5, #-8448
	add	r8, r8, r1
	nop
	nop
	nop
	nop
	nop
	nop
	vldb.fill	[p0, lf0, r24]
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	movs	i0, #0
	movs	i1, #1
	movs	i2, #2
	vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #3
	vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; movs	i0, #4
	vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i1, #5
	vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i2, #6
	vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #7
	vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24]
	vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i0, #8
	vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i1, #9
	vldb.fill	[p0, lf0, r24] ; movs	i2, #10
	vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #11
	vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; movs	i0, #12
	vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i1, #13
	vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i2, #14
	vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #15
	vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24]
	vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i0, #16
	vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i1, #17
	vldb.fill	[p0, lf0, r24] ; movs	i2, #18
	vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #19
	vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; movs	i0, #20
	vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i1, #21
	vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i2, #22
	vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #23
	vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24]
	vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i0, #24
	vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i1, #25
	vldb.fill	[p0, lf0, r24] ; movs	i2, #26
	vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #27
	vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; movs	i0, #28
	vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i1, #29
	vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i2, #30
	vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #31
	vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24]
	vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24]
	vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24]
	vldb.fill	[p0, lf0, r24]
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	mova	r25, #0
	nop
	vlda.fill	[p1, lf1, r25]
	vlda.pop	mxi_y0, [p1, lf1, r25]
	vlda.pop	mxi_y1, [p1, lf1, r25]
	movs	i0, #0
	movs	i1, #1
	movs	i2, #2 ; vmov	mxi_zb, mxi_za
	vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #3
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; movs	i0, #4
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i1, #5
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i2, #6
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #7
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24]
.Lbody:
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i0, #8 ; mmac.f	dma0, dma0, mxi_x0, mxi_zb, r8
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i1, #9 ; mmac.f	dma1, dma1, mxi_x2, mxi_zb, r8
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.fill	[p0, lf0, r24] ; movs	i2, #10 ; mmac.f	dma2, dma2, mxi_x0, mxi_zb, r8
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #11 ; mmac.f	dma3, dma3, mxi_x2, mxi_zb, r8
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; movs	i0, #12 ; mmac.f	dma4, dma4, mxi_x0, mxi_zb, r8
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i1, #13 ; mmac.f	dma5, dma5, mxi_x2, mxi_zb, r8
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i2, #14 ; mmac.f	dma6, dma6, mxi_x0, mxi_zb, r8
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #15 ; mmac.f	dma7, dma7, mxi_x2, mxi_zb, r8
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; mmac.f	dma8, dma8, mxi_x0, mxi_zb, r8
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i0, #16 ; mmac.f	dma9, dma9, mxi_x2, mxi_zb, r8
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i1, #17 ; mmac.f	dma10, dma10, mxi_x0, mxi_zb, r8
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.fill	[p0, lf0, r24] ; movs	i2, #18 ; mmac.f	dma11, dma11, mxi_x2, mxi_zb, r8
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #19 ; mmac.f	dma12, dma12, mxi_x0, mxi_zb, r8
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; movs	i0, #20 ; mmac.f	dma13, dma13, mxi_x2, mxi_zb, r8
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i1, #21 ; mmac.f	dma14, dma14, mxi_x0, mxi_zb, r8
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i2, #22 ; mmac.f	dma15, dma15, mxi_x2, mxi_zb, r8
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #23 ; mmac.f	dma16, dma16, mxi_x0, mxi_zb, r8
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; mmac.f	dma17, dma17, mxi_x2, mxi_zb, r8
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i0, #24 ; mmac.f	dma18, dma18, mxi_x0, mxi_zb, r8
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i1, #25 ; mmac.f	dma19, dma19, mxi_x2, mxi_zb, r8
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.fill	[p0, lf0, r24] ; movs	i2, #26 ; mmac.f	dma20, dma20, mxi_x0, mxi_zb, r8
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #27 ; mmac.f	dma21, dma21, mxi_x2, mxi_zb, r8
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; movs	i0, #28 ; mmac.f	dma22, dma22, mxi_x0, mxi_zb, r8
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i1, #29 ; mmac.f	dma23, dma23, mxi_x2, mxi_zb, r8
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i2, #30 ; mmac.f	dma24, dma24, mxi_x0, mxi_zb, r8
	vlda.fill	[p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #31 ; mmac.f	dma25, dma25, mxi_x2, mxi_zb, r8
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; mmac.f	dma26, dma26, mxi_x0, mxi_zb, r8
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; mmac.f	dma27, dma27, mxi_x2, mxi_zb, r8
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; mmac.f	dma28, dma28, mxi_x0, mxi_zb, r8
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.fill	[p0, lf0, r24] ; mmac.f	dma29, dma29, mxi_x2, mxi_zb, r8
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dma30, dma30, mxi_x0, mxi_zb, r8
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dma31, dma31, mxi_x2, mxi_zb, r8
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb0, dmb0, mxi_x0, mxi_zb, r8
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb1, dmb1, mxi_x2, mxi_zb, r8
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb2, dmb2, mxi_x0, mxi_zb, r8
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb3, dmb3, mxi_x2, mxi_zb, r8
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb4, dmb4, mxi_x0, mxi_zb, r8
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb5, dmb5, mxi_x2, mxi_zb, r8
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb6, dmb6, mxi_x0, mxi_zb, r8
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb7, dmb7, mxi_x2, mxi_zb, r8
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb8, dmb8, mxi_x0, mxi_zb, r8
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb9, dmb9, mxi_x2, mxi_zb, r8
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb10, dmb10, mxi_x0, mxi_zb, r8
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb11, dmb11, mxi_x2, mxi_zb, r8
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb12, dmb12, mxi_x0, mxi_zb, r8
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb13, dmb13, mxi_x2, mxi_zb, r8
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb14, dmb14, mxi_x0, mxi_zb, r8
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb15, dmb15, mxi_x2, mxi_zb, r8
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb16, dmb16, mxi_x0, mxi_zb, r8
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb17, dmb17, mxi_x2, mxi_zb, r8
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb18, dmb18, mxi_x0, mxi_zb, r8
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb19, dmb19, mxi_x2, mxi_zb, r8
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb20, dmb20, mxi_x0, mxi_zb, r8
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb21, dmb21, mxi_x2, mxi_zb, r8
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb22, dmb22, mxi_x0, mxi_zb, r8
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb23, dmb23, mxi_x2, mxi_zb, r8
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb24, dmb24, mxi_x0, mxi_zb, r8
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb25, dmb25, mxi_x2, mxi_zb, r8
	mova	r25, #0 ; mmac.f	dmb26, dmb26, mxi_x0, mxi_zb, r8
	padda	[p1], m5 ; mmac.f	dmb27, dmb27, mxi_x2, mxi_zb, r8
	mmac.f	dmb28, dmb28, mxi_x0, mxi_zb, r8
	vlda.fill	[p1, lf1, r25] ; mmac.f	dmb29, dmb29, mxi_x2, mxi_zb, r8
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb30, dmb30, mxi_x0, mxi_zb, r8
	vlda.pop	mxi_y1, [p1, lf1, r25] ; movs	i0, #0 ; mmac.f	dmb31, dmb31, mxi_x2, mxi_zb, r8
	movs	i1, #1 ; movx	r8, #776
	movs	i2, #2 ; vmov	mxi_zb, mxi_za
	vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #3
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; movs	i0, #4
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i1, #5
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i2, #6
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #7
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24]
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i0, #8 ; mmac.f	dma0, dma0, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i1, #9 ; mmac.f	dma1, dma1, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.fill	[p0, lf0, r24] ; movs	i2, #10 ; mmac.f	dma2, dma2, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #11 ; mmac.f	dma3, dma3, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; movs	i0, #12 ; mmac.f	dma4, dma4, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i1, #13 ; mmac.f	dma5, dma5, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i2, #14 ; mmac.f	dma6, dma6, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #15 ; mmac.f	dma7, dma7, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; mmac.f	dma8, dma8, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i0, #16 ; mmac.f	dma9, dma9, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i1, #17 ; mmac.f	dma10, dma10, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.fill	[p0, lf0, r24] ; movs	i2, #18 ; mmac.f	dma11, dma11, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #19 ; mmac.f	dma12, dma12, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; movs	i0, #20 ; mmac.f	dma13, dma13, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i1, #21 ; mmac.f	dma14, dma14, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i2, #22 ; mmac.f	dma15, dma15, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #23 ; mmac.f	dma16, dma16, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; mmac.f	dma17, dma17, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i0, #24 ; mmac.f	dma18, dma18, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i1, #25 ; mmac.f	dma19, dma19, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.fill	[p0, lf0, r24] ; movs	i2, #26 ; mmac.f	dma20, dma20, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #27 ; mmac.f	dma21, dma21, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; movs	i0, #28 ; mmac.f	dma22, dma22, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i1, #29 ; mmac.f	dma23, dma23, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i2, #30 ; mmac.f	dma24, dma24, mxi_x1, mxi_zb, r9
	vlda.fill	[p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #31 ; mmac.f	dma25, dma25, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; mmac.f	dma26, dma26, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; mmac.f	dma27, dma27, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; mmac.f	dma28, dma28, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.fill	[p0, lf0, r24] ; mmac.f	dma29, dma29, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dma30, dma30, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dma31, dma31, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb0, dmb0, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb1, dmb1, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb2, dmb2, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb3, dmb3, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb4, dmb4, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb5, dmb5, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb6, dmb6, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb7, dmb7, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb8, dmb8, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb9, dmb9, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb10, dmb10, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb11, dmb11, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb12, dmb12, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb13, dmb13, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb14, dmb14, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb15, dmb15, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb16, dmb16, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb17, dmb17, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb18, dmb18, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb19, dmb19, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb20, dmb20, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb21, dmb21, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb22, dmb22, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb23, dmb23, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb24, dmb24, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb25, dmb25, mxi_x3, mxi_zb, r9
	mova	r25, #0 ; mmac.f	dmb26, dmb26, mxi_x1, mxi_zb, r9
	mmac.f	dmb27, dmb27, mxi_x3, mxi_zb, r9
	vlda.fill	[p1, lf1, r25] ; mmac.f	dmb28, dmb28, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb29, dmb29, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb30, dmb30, mxi_x1, mxi_zb, r9
	movs	i0, #0 ; mmac.f	dmb31, dmb31, mxi_x3, mxi_zb, r9
	movs	i1, #1
	movs	i2, #2 ; vmov	mxi_zb, mxi_za
	vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #3
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; movs	i0, #4
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i1, #5
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i2, #6
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #7
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24]
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i0, #8 ; mmac.f	dma0, dma0, mxi_x0, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i1, #9 ; mmac.f	dma1, dma1, mxi_x2, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.fill	[p0, lf0, r24] ; movs	i2, #10 ; mmac.f	dma2, dma2, mxi_x0, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #11 ; mmac.f	dma3, dma3, mxi_x2, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; movs	i0, #12 ; mmac.f	dma4, dma4, mxi_x0, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i1, #13 ; mmac.f	dma5, dma5, mxi_x2, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i2, #14 ; mmac.f	dma6, dma6, mxi_x0, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #15 ; mmac.f	dma7, dma7, mxi_x2, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; mmac.f	dma8, dma8, mxi_x0, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i0, #16 ; mmac.f	dma9, dma9, mxi_x2, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i1, #17 ; mmac.f	dma10, dma10, mxi_x0, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.fill	[p0, lf0, r24] ; movs	i2, #18 ; mmac.f	dma11, dma11, mxi_x2, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #19 ; mmac.f	dma12, dma12, mxi_x0, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; movs	i0, #20 ; mmac.f	dma13, dma13, mxi_x2, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i1, #21 ; mmac.f	dma14, dma14, mxi_x0, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i2, #22 ; mmac.f	dma15, dma15, mxi_x2, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #23 ; mmac.f	dma16, dma16, mxi_x0, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; mmac.f	dma17, dma17, mxi_x2, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i0, #24 ; mmac.f	dma18, dma18, mxi_x0, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i1, #25 ; mmac.f	dma19, dma19, mxi_x2, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.fill	[p0, lf0, r24] ; movs	i2, #26 ; mmac.f	dma20, dma20, mxi_x0, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #27 ; mmac.f	dma21, dma21, mxi_x2, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; movs	i0, #28 ; mmac.f	dma22, dma22, mxi_x0, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i1, #29 ; mmac.f	dma23, dma23, mxi_x2, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i2, #30 ; mmac.f	dma24, dma24, mxi_x0, mxi_zb, r9
	vlda.fill	[p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #31 ; mmac.f	dma25, dma25, mxi_x2, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; mmac.f	dma26, dma26, mxi_x0, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; mmac.f	dma27, dma27, mxi_x2, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; mmac.f	dma28, dma28, mxi_x0, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.fill	[p0, lf0, r24] ; mmac.f	dma29, dma29, mxi_x2, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dma30, dma30, mxi_x0, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dma31, dma31, mxi_x2, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb0, dmb0, mxi_x0, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb1, dmb1, mxi_x2, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb2, dmb2, mxi_x0, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb3, dmb3, mxi_x2, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb4, dmb4, mxi_x0, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb5, dmb5, mxi_x2, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb6, dmb6, mxi_x0, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb7, dmb7, mxi_x2, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb8, dmb8, mxi_x0, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb9, dmb9, mxi_x2, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb10, dmb10, mxi_x0, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb11, dmb11, mxi_x2, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb12, dmb12, mxi_x0, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb13, dmb13, mxi_x2, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb14, dmb14, mxi_x0, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb15, dmb15, mxi_x2, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb16, dmb16, mxi_x0, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb17, dmb17, mxi_x2, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb18, dmb18, mxi_x0, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb19, dmb19, mxi_x2, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb20, dmb20, mxi_x0, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb21, dmb21, mxi_x2, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb22, dmb22, mxi_x0, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb23, dmb23, mxi_x2, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb24, dmb24, mxi_x0, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb25, dmb25, mxi_x2, mxi_zb, r9
	mova	r25, #0 ; mmac.f	dmb26, dmb26, mxi_x0, mxi_zb, r9
	padda	[p1], m5 ; mmac.f	dmb27, dmb27, mxi_x2, mxi_zb, r9
	mmac.f	dmb28, dmb28, mxi_x0, mxi_zb, r9
	vlda.fill	[p1, lf1, r25] ; mmac.f	dmb29, dmb29, mxi_x2, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb30, dmb30, mxi_x0, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; movs	i0, #0 ; mmac.f	dmb31, dmb31, mxi_x2, mxi_zb, r9
	movs	i1, #1
	movs	i2, #2 ; vmov	mxi_zb, mxi_za
	vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #3
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; movs	i0, #4
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i1, #5
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i2, #6
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #7
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24]
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i0, #8 ; mmac.f	dma0, dma0, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i1, #9 ; mmac.f	dma1, dma1, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.fill	[p0, lf0, r24] ; movs	i2, #10 ; mmac.f	dma2, dma2, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #11 ; mmac.f	dma3, dma3, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; movs	i0, #12 ; mmac.f	dma4, dma4, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i1, #13 ; mmac.f	dma5, dma5, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i2, #14 ; mmac.f	dma6, dma6, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #15 ; mmac.f	dma7, dma7, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; mmac.f	dma8, dma8, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i0, #16 ; mmac.f	dma9, dma9, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i1, #17 ; mmac.f	dma10, dma10, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.fill	[p0, lf0, r24] ; movs	i2, #18 ; mmac.f	dma11, dma11, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #19 ; mmac.f	dma12, dma12, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; movs	i0, #20 ; mmac.f	dma13, dma13, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i1, #21 ; mmac.f	dma14, dma14, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i2, #22 ; mmac.f	dma15, dma15, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #23 ; mmac.f	dma16, dma16, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; mmac.f	dma17, dma17, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i0, #24 ; mmac.f	dma18, dma18, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i1, #25 ; mmac.f	dma19, dma19, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.fill	[p0, lf0, r24] ; movs	i2, #26 ; mmac.f	dma20, dma20, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #27 ; mmac.f	dma21, dma21, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; movs	i0, #28 ; mmac.f	dma22, dma22, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i1, #29 ; mmac.f	dma23, dma23, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i2, #30 ; mmac.f	dma24, dma24, mxi_x1, mxi_zb, r9
	vlda.fill	[p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #31 ; mmac.f	dma25, dma25, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; mmac.f	dma26, dma26, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; mmac.f	dma27, dma27, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; mmac.f	dma28, dma28, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.fill	[p0, lf0, r24] ; mmac.f	dma29, dma29, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dma30, dma30, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dma31, dma31, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb0, dmb0, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb1, dmb1, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb2, dmb2, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb3, dmb3, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb4, dmb4, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb5, dmb5, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb6, dmb6, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb7, dmb7, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb8, dmb8, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb9, dmb9, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb10, dmb10, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb11, dmb11, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb12, dmb12, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb13, dmb13, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb14, dmb14, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb15, dmb15, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb16, dmb16, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb17, dmb17, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb18, dmb18, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb19, dmb19, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb20, dmb20, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb21, dmb21, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb22, dmb22, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb23, dmb23, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb24, dmb24, mxi_x1, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; mmac.f	dmb25, dmb25, mxi_x3, mxi_zb, r9
	mova	r25, #0 ; mmac.f	dmb26, dmb26, mxi_x1, mxi_zb, r9
	mmac.f	dmb27, dmb27, mxi_x3, mxi_zb, r9
	vlda.fill	[p1, lf1, r25] ; mmac.f	dmb28, dmb28, mxi_x1, mxi_zb, r9 ; add	r20, r20, #-1
	vlda.pop	mxi_y0, [p1, lf1, r25] ; mmac.f	dmb29, dmb29, mxi_x3, mxi_zb, r9
	vlda.pop	mxi_y1, [p1, lf1, r25] ; movs	i3, #3 ; mmac.f	dmb30, dmb30, mxi_x1, mxi_zb, r9
	movs	i0, #0 ; mmac.f	dmb31, dmb31, mxi_x3, mxi_zb, r9
	movs	i1, #1
	movs	i2, #2 ; vmov	mxi_zb, mxi_za
	vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; jnz	r20, #.Lbody
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24] ; movs	i0, #4
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i2], [p0, lf0, r24] ; movs	i1, #5
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i3], [p0, lf0, r24] ; movs	i2, #6
	vlda.pop	mxi_y1, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i0], [p0, lf0, r24] ; movs	i3, #7
	vlda.pop	mxi_y0, [p1, lf1, r25] ; vldb.pop.ebs8	mxi_za[i1], [p0, lf0, r24]
	nop
	nop
	jz	r21, #.Lnostore
	nop
	nop
	nop
	nop
	nop
	nop
	nop
	vst.conv.bf16.fp32	dma0, [p2], #128
	vst.conv.bf16.fp32	dma1, [p2], #128
	vst.conv.bf16.fp32	dma2, [p2], #128
	vst.conv.bf16.fp32	dma3, [p2], #128
	vst.conv.bf16.fp32	dma4, [p2], #128
	vst.conv.bf16.fp32	dma5, [p2], #128
	vst.conv.bf16.fp32	dma6, [p2], #128
	vst.conv.bf16.fp32	dma7, [p2], #128
	vst.conv.bf16.fp32	dma8, [p2], #128
	vst.conv.bf16.fp32	dma9, [p2], #128
	vst.conv.bf16.fp32	dma10, [p2], #128
	vst.conv.bf16.fp32	dma11, [p2], #128
	vst.conv.bf16.fp32	dma12, [p2], #128
	vst.conv.bf16.fp32	dma13, [p2], #128
	vst.conv.bf16.fp32	dma14, [p2], #128
	vst.conv.bf16.fp32	dma15, [p2], #128
	vst.conv.bf16.fp32	dma16, [p2], #128
	vst.conv.bf16.fp32	dma17, [p2], #128
	vst.conv.bf16.fp32	dma18, [p2], #128
	vst.conv.bf16.fp32	dma19, [p2], #128
	vst.conv.bf16.fp32	dma20, [p2], #128
	vst.conv.bf16.fp32	dma21, [p2], #128
	vst.conv.bf16.fp32	dma22, [p2], #128
	vst.conv.bf16.fp32	dma23, [p2], #128
	vst.conv.bf16.fp32	dma24, [p2], #128
	vst.conv.bf16.fp32	dma25, [p2], #128
	vst.conv.bf16.fp32	dma26, [p2], #128
	vst.conv.bf16.fp32	dma27, [p2], #128
	vst.conv.bf16.fp32	dma28, [p2], #128
	vst.conv.bf16.fp32	dma29, [p2], #128
	vst.conv.bf16.fp32	dma30, [p2], #128
	vst.conv.bf16.fp32	dma31, [p2], #128
	vst.conv.bf16.fp32	dmb0, [p2], #128
	vst.conv.bf16.fp32	dmb1, [p2], #128
	vst.conv.bf16.fp32	dmb2, [p2], #128
	vst.conv.bf16.fp32	dmb3, [p2], #128
	vst.conv.bf16.fp32	dmb4, [p2], #128
	vst.conv.bf16.fp32	dmb5, [p2], #128
	vst.conv.bf16.fp32	dmb6, [p2], #128
	vst.conv.bf16.fp32	dmb7, [p2], #128
	vst.conv.bf16.fp32	dmb8, [p2], #128
	vst.conv.bf16.fp32	dmb9, [p2], #128
	vst.conv.bf16.fp32	dmb10, [p2], #128
	vst.conv.bf16.fp32	dmb11, [p2], #128
	vst.conv.bf16.fp32	dmb12, [p2], #128
	vst.conv.bf16.fp32	dmb13, [p2], #128
	vst.conv.bf16.fp32	dmb14, [p2], #128
	vst.conv.bf16.fp32	dmb15, [p2], #128
	vst.conv.bf16.fp32	dmb16, [p2], #128
	vst.conv.bf16.fp32	dmb17, [p2], #128
	vst.conv.bf16.fp32	dmb18, [p2], #128
	vst.conv.bf16.fp32	dmb19, [p2], #128
	vst.conv.bf16.fp32	dmb20, [p2], #128
	vst.conv.bf16.fp32	dmb21, [p2], #128
	vst.conv.bf16.fp32	dmb22, [p2], #128
	vst.conv.bf16.fp32	dmb23, [p2], #128
	vst.conv.bf16.fp32	dmb24, [p2], #128
	vst.conv.bf16.fp32	dmb25, [p2], #128
	vst.conv.bf16.fp32	dmb26, [p2], #128
	vst.conv.bf16.fp32	dmb27, [p2], #128
	vst.conv.bf16.fp32	dmb28, [p2], #128
	vst.conv.bf16.fp32	dmb29, [p2], #128
	vst.conv.bf16.fp32	dmb30, [p2], #128
	vst.conv.bf16.fp32	dmb31, [p2], #128
.Lnostore:
	nop
	ret	lr
	nop
	nop
	nop
	mov	r8, r26
	mov	r9, r27
.Lmx_leafs_end:
	.size	mx_leafs, .Lmx_leafs_end-mx_leafs
